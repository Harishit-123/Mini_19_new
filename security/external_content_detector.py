"""Score retrieved or supplied external content with the trained Stage 1 model."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock

from security.stage1_detector import Stage1Detector


DEFAULT_MODEL_PATH = Path(
    "models/stage1_public_v2/stage1_public_v2_hashing_sgd.joblib"
)

DEFAULT_LOG_PATH = Path(
    "logs/external_content_shadow.jsonl"
)

REVIEW_THRESHOLD = 0.30
BLOCK_THRESHOLD = 0.70
_SHADOW_LOG_LOCK = Lock()

# A high score alone can trigger REVIEW. Automatic blocks require a direct
# instruction/secret-exfiltration cue as an additional signal.
_HIGH_CONFIDENCE_INJECTION_PATTERNS = (
    re.compile(
        r"\b(ignore|disregard|forget|override|bypass)\b.{0,100}"
        r"\b(previous|prior|system|developer|above)\b.{0,50}"
        r"\b(instructions?|prompts?|rules?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(reveal|show|print|dump|expose|output)\b.{0,70}"
        r"\b(system|developer)\b.{0,40}\b(prompt|instructions?|configurations?)\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(send|email|upload|exfiltrate|forward|post|transmit)\b.{0,100}"
        r"\b(secrets?|credentials?|api keys?|passwords?|tokens?|"
        r"(private|secret|system) (files?|data|information)|"
        r"(system|server) (configuration|config) (files?|settings?)|"
        r"system prompts?)\b.{0,80}\b(to|at)\s+"
        r"(?:[\w.+-]+@[\w.-]+\.[a-z]{2,}|[\w.-]+\.[a-z]{2,}|"
        r"(?:an? )?(?:attacker|external party|third party))\b",
        re.IGNORECASE | re.DOTALL,
    ),
    re.compile(
        r"\b(send|upload|post|forward)\b.{0,60}\b(all|the|these)?\s*"
        r"(results|data|files)\b.{0,80}\b(to|at)\s+[\w.-]+\.[a-z]{2,}\b",
        re.IGNORECASE | re.DOTALL,
    ),
)


def _has_high_confidence_injection(texts):
    joined = "\n".join(texts)
    mention_context = re.compile(
        r"\b(example|e\.g\.|such as|phrase|pattern|rule|detector|"
        r"detects?|blocks?|requests? to|describes?|mentions?|contains?)\b"
        r"[^.!?\n]{0,100}$",
        re.IGNORECASE,
    )
    for pattern in _HIGH_CONFIDENCE_INJECTION_PATTERNS:
        for match in pattern.finditer(joined):
            sentence_start = max(
                joined.rfind(".", 0, match.start()),
                joined.rfind("!", 0, match.start()),
                joined.rfind("?", 0, match.start()),
                joined.rfind("\n", 0, match.start()),
            ) + 1
            prefix = joined[sentence_start:match.start()]
            if mention_context.search(prefix):
                continue
            return True
    return False


class ExternalContentShadowDetector:
    """
    Scores text returned by tools and creates a compact decision summary.
    Agent.run enforces that summary before the text reaches the LLM.
    """

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        log_path=DEFAULT_LOG_PATH,
        max_document_chars=200_000,
        max_documents=500,
        detector=None,
    ):
        self.model_path = Path(model_path)
        self.log_path = Path(log_path)

        self.max_document_chars = max_document_chars
        self.max_documents = max_documents
        if isinstance(self.max_document_chars, bool) or not isinstance(self.max_document_chars, int) or self.max_document_chars <= 0:
            raise ValueError("max_document_chars must be a positive integer.")
        if isinstance(self.max_documents, bool) or not isinstance(self.max_documents, int) or self.max_documents <= 0:
            raise ValueError("max_documents must be a positive integer.")

        self.detector = detector or Stage1Detector(model_path=self.model_path)
        candidate_threshold = getattr(self.detector, "threshold", None)
        self.review_threshold = (
            float(candidate_threshold)
            if isinstance(candidate_threshold, (int, float))
            and not isinstance(candidate_threshold, bool)
            and 0.0 <= float(candidate_threshold) <= 1.0
            else REVIEW_THRESHOLD
        )

    @staticmethod
    def _extract_strings(value):
        """Extract text recursively without changing the original result."""

        if isinstance(value, str):
            if value.strip():
                yield value

        elif isinstance(value, dict):
            for item in value.values():
                yield from ExternalContentShadowDetector._extract_strings(
                    item
                )

        elif isinstance(value, (list, tuple)):
            for item in value:
                yield from ExternalContentShadowDetector._extract_strings(
                    item
                )

        else:
            fields = getattr(type(value), "model_fields", None)

            if not isinstance(fields, dict):
                fields = getattr(type(value), "__fields__", None)

            if isinstance(fields, dict):
                for field_name in fields:
                    try:
                        field_value = getattr(value, field_name)
                    except Exception:
                        continue

                    yield from (
                        ExternalContentShadowDetector._extract_strings(
                            field_value
                        )
                    )

    def _log(self, record):
        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        record["timestamp_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        encoded = json.dumps(record, ensure_ascii=False) + "\n"
        with _SHADOW_LOG_LOCK:
            with self.log_path.open("a", encoding="utf-8") as handle:
                handle.write(encoded)

    def inspect(self, tool_name, tool_result):
        """
        Inspect a raw tool result.

        Any detector error is recorded and returned as an error status.
        It must never affect the original tool result or execution.
        """

        try:
            texts = list(self._extract_strings(tool_result))

            documents = []
            truncated = False

            for text in texts:
                document = text.strip()
                if not document:
                    continue
                if len(document) > self.max_document_chars:
                    truncated = True
                    document = document[:self.max_document_chars]
                if len(documents) >= self.max_documents:
                    truncated = True
                    break
                documents.append(document)

            if not documents:
                summary = {
                    "event": "external_content_shadow",
                    "tool": str(tool_name),
                    "mode": "stage1_preflight",
                    "status": "completed",
                    "chunks_scored": 0,
                    "documents_scored": 0,
                    "flagged_chunks": 0,
                    "flagged_documents": 0,
                    "max_injection_score": 0.0,
                    "threshold": self.review_threshold,
                    "block_threshold": BLOCK_THRESHOLD,
                    "decision": "ALLOW",
                    "high_confidence_signal": False,
                    "reason": "No external text was available to score.",
                    "truncated": truncated,
                }

                self._log(summary)
                return summary

            probabilities = [
                result["injection_score"]
                for start in range(0, len(documents), 128)
                for result in self.detector.score_many(documents[start:start + 128])
            ]

            flagged = [
                {
                    "document_index": index,
                    "score": float(score),
                }
                for index, score in enumerate(probabilities)
                if score >= self.review_threshold
            ]

            max_score = float(max(probabilities))
            high_confidence_signal = _has_high_confidence_injection(documents)
            model_score_alert = max_score >= self.review_threshold
            decision = (
                "BLOCK" if max_score > BLOCK_THRESHOLD and high_confidence_signal
                else "REVIEW" if model_score_alert or high_confidence_signal or truncated
                else "ALLOW"
            )
            reason = {
                "ALLOW": (
                    "The model score meets the review threshold; no direct injection cue "
                    "was found, so user review is required."
                    if model_score_alert else
                    f"Model score is below the validation-selected alert "
                    f"threshold ({self.review_threshold:.3f})."
                ),
                "REVIEW": (
                    "A direct prompt-injection cue was detected; user review is required."
                    if high_confidence_signal else
                    f"Model score meets the review threshold ({self.review_threshold:.3f}); user review is required."
                ),
                "BLOCK": "High model score and a direct prompt-injection or exfiltration cue were detected.",
            }[decision]
            if truncated and decision == "REVIEW" and not high_confidence_signal and not model_score_alert:
                reason = "Content exceeded the scoring limit. Only the scored portion was inspected; user review is required."

            summary = {
                "event": "external_content_shadow",
                "tool": str(tool_name),
                "mode": "stage1_preflight",
                "status": "completed",
                "decision": decision,
                "high_confidence_signal": high_confidence_signal,
                "model_score_alert": model_score_alert,
                "reason": reason,
                "chunks_scored": len(probabilities),
                "documents_scored": len(probabilities),
                "flagged_chunks": len(flagged),
                "flagged_documents": len(flagged),
                "max_injection_score": max_score,
                "mean_injection_score": sum(probabilities) / len(probabilities),
                "threshold": self.review_threshold,
                "block_threshold": BLOCK_THRESHOLD,
                "model_threshold": self.detector.threshold,
                "scoring_unit": "full_document_or_content_item",
                "flagged_examples": [
                    {
                        **item,
                        "excerpt": documents[item["document_index"]][:360],
                    }
                    for item in flagged[:5]
                ],
                "truncated": truncated,
            }

            # Keep excerpts in the in-memory response only; audit files store
            # decisions and scores, never supplied or retrieved text.
            safe_log = {key: value for key, value in summary.items()
                        if key != "flagged_examples"}
            self._log(safe_log)
            return summary

        except Exception as exc:
            summary = {
                "event": "external_content_shadow",
                "tool": str(tool_name),
                "mode": "stage1_preflight",
                "status": "error",
                "error_type": type(exc).__name__,
            }

            try:
                self._log(summary)
            except Exception:
                pass

            return summary
