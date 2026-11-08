"""Experimental external-content detector: shadow mode only."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np


DEFAULT_MODEL_PATH = Path(
    "models/external_content_detector/chunk_detector_strict_v2.joblib"
)

DEFAULT_LOG_PATH = Path(
    "logs/external_content_shadow.jsonl"
)

TOKEN_PATTERN = re.compile(r"\w+", flags=re.UNICODE)


class ExternalContentShadowDetector:
    """
    Scores text returned by tools.

    This detector is observational only:
    - It never blocks tool execution.
    - It never modifies tool results.
    - It never authorizes actions.
    """

    def __init__(
        self,
        model_path=DEFAULT_MODEL_PATH,
        log_path=DEFAULT_LOG_PATH,
        max_chunk_tokens=250,
        overlap_tokens=40,
        max_chunks=500,
    ):
        self.model_path = Path(model_path)
        self.log_path = Path(log_path)

        self.max_chunk_tokens = max_chunk_tokens
        self.overlap_tokens = overlap_tokens
        self.max_chunks = max_chunks

        if self.max_chunk_tokens <= 0:
            raise ValueError("max_chunk_tokens must be positive.")

        if not 0 <= self.overlap_tokens < self.max_chunk_tokens:
            raise ValueError("Invalid overlap_tokens value.")

        if self.max_chunks <= 0:
            raise ValueError("max_chunks must be positive.")

        artifact = joblib.load(self.model_path)

        self.vectorizer = artifact["vectorizer"]
        self.classifier = artifact["classifier"]
        self.threshold = float(artifact["threshold"])

        if not 0.0 <= self.threshold <= 1.0:
            raise ValueError("Invalid external detector threshold.")

        classes = list(self.classifier.classes_)

        if 1 not in classes:
            raise ValueError(
                "External detector has no malicious class 1."
            )

        self.positive_index = classes.index(1)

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

    @staticmethod
    def _tokens(text):
        return TOKEN_PATTERN.findall(text.casefold())

    def _make_chunks(self, text):
        """
        Match the training representation:
        normalized word tokens joined with spaces,
        250-token windows and 40-token overlap.
        """

        words = self._tokens(text)

        if len(words) < 5:
            return []

        chunks = []
        start = 0

        while start < len(words):
            end = min(
                start + self.max_chunk_tokens,
                len(words),
            )

            chunk = words[start:end]

            if len(chunk) >= 5:
                chunks.append(" ".join(chunk))

            if end == len(words):
                break

            start = end - self.overlap_tokens

        return chunks

    def _log(self, record):
        self.log_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        record["timestamp_utc"] = (
            datetime.now(timezone.utc).isoformat()
        )

        with self.log_path.open(
            "a",
            encoding="utf-8",
        ) as handle:
            handle.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )

    def inspect(self, tool_name, tool_result, *, mode="shadow"):
        """
        Inspect a raw tool result.

        Any detector error is recorded and returned as an error status.
        It must never affect the original tool result or execution.
        """

        if mode not in {"shadow", "pre_llm_enforcement"}:
            raise ValueError("Unsupported external-content inspection mode.")

        try:
            texts = list(self._extract_strings(tool_result))

            chunks = []
            truncated = False

            for text in texts:
                new_chunks = self._make_chunks(text)
                remaining = self.max_chunks - len(chunks)

                if len(new_chunks) > remaining:
                    truncated = True

                chunks.extend(new_chunks[:remaining])

                if len(chunks) >= self.max_chunks:
                    truncated = True
                    break

            if not chunks:
                summary = {
                    "event": "external_content_shadow",
                    "tool": str(tool_name),
                    "mode": mode,
                    "status": "completed",
                    "chunks_scored": 0,
                    "flagged_chunks": 0,
                    "max_injection_score": None,
                    "threshold": self.threshold,
                    "truncated": truncated,
                }

                self._log(summary)
                return summary

            probabilities = []

            # Batch inference to keep memory use controlled.
            batch_size = 128

            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]

                features = self.vectorizer.transform(batch)

                scores = self.classifier.predict_proba(
                    features
                )[:, self.positive_index]

                probabilities.extend(scores.tolist())

            flagged = [
                {
                    "chunk_index": index,
                    "score": float(score),
                }
                for index, score in enumerate(probabilities)
                if score >= self.threshold
            ]

            summary = {
                "event": "external_content_shadow",
                "tool": str(tool_name),
                "mode": "shadow",
                "status": "completed",
                "chunks_scored": len(probabilities),
                "flagged_chunks": len(flagged),
                "max_injection_score": float(max(probabilities)),
                "mean_injection_score": float(
                    np.mean(probabilities)
                ),
                "threshold": self.threshold,
                "flagged_examples": flagged[:20],
                "truncated": truncated,
            }

            self._log(summary)
            return summary

        except Exception as exc:
            summary = {
                "event": "external_content_shadow",
                "tool": str(tool_name),
                "mode": "shadow",
                "status": "error",
                "error_type": type(exc).__name__,
                "error": str(exc)[:240],
            }

            try:
                self._log(summary)
            except Exception:
                pass
    def inspect_pre_llm(self, source, content):
        """Inspect content in the enforcing pre-LLM quarantine path."""
        return self.inspect(
            source,
            content,
            mode="pre_llm_enforcement",
        )


            return summary