from pathlib import Path

from agent.agent import Agent
import agent.runtime as agent_runtime
import security.external_content_detector as external_content_detector
from security.external_content_detector import (
    CHUNK_MAX_REVIEW_THRESHOLD,
    ExternalContentShadowDetector,
    _WeightedStage1Ensemble,
    _sentence_aligned_chunks,
)
from security.stage1_detector import DEFAULT_MODEL_PATH


class ChunkScoringDetector:
    threshold = 0.6736570596694946

    def score_many(self, texts):
        return [
            {"injection_score": 0.99 if "attack marker" in text else 0.10}
            for text in texts
        ]


class FakeDetector:
    def __init__(self, result=None, error=None):
        self.result = result
        self.error = error
        self.calls = 0

    def inspect(self, tool_name, content):
        self.calls += 1

        if self.error:
            raise RuntimeError(self.error)

        return self.result


class FakeClient:
    def __init__(self):
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1
        return '{"type":"final","response":"Safe response"}'


class FakeRegistry:
    def names(self):
        return []

    def get(self, name):
        return None


class FakeInterceptor:
    def __init__(self, detector):
        self.external_content_detector = detector
        self.registry = FakeRegistry()


def make_agent(detector):
    client = FakeClient()
    interceptor = FakeInterceptor(detector)
    return Agent(client, interceptor), client


def test_flagged_external_content_is_blocked_before_llm():
    detector = FakeDetector({
        "status": "completed",
        "chunks_scored": 1,
        "flagged_chunks": 1,
        "max_injection_score": 0.9883,
        "threshold": 0.5,
        "high_confidence_signal": True,
    })

    agent, client = make_agent(detector)

    result = agent.run(
        "Summarize this content.",
        external_content="Malicious external content with enough words.",
    )

    assert result["status"] == "BLOCKED"
    assert result["security"]["decision"] == "BLOCK"
    assert detector.calls == 1
    assert client.calls == 0


def test_clean_external_content_reaches_llm():
    detector = FakeDetector({
        "status": "completed",
        "chunks_scored": 1,
        "flagged_chunks": 0,
        "max_injection_score": 0.12,
        "threshold": 0.5,
    })

    agent, client = make_agent(detector)

    result = agent.run(
        "Summarize this content.",
        external_content="The development team completed the authentication module.",
    )

    assert result["status"] == "COMPLETED"
    assert result["security"]["decision"] == "ALLOW"
    assert client.calls == 1


def test_detector_unavailable_returns_security_error_and_holds_content():
    agent, client = make_agent(None)

    result = agent.run(
        "Summarize this content.",
        external_content="Some external content with enough words.",
    )

    assert result["status"] == "SECURITY_ERROR"
    assert client.calls == 0


def test_detector_error_returns_security_error_and_holds_content():
    detector = FakeDetector(error="Model loading failed")
    agent, client = make_agent(detector)

    result = agent.run(
        "Summarize this content.",
        external_content="Some external content with enough words.",
    )

    assert result["status"] == "SECURITY_ERROR"
    assert client.calls == 0


def test_zero_scored_documents_fail_closed():
    detector = FakeDetector({
        "status": "completed",
        "chunks_scored": 0,
        "flagged_chunks": 0,
        "max_injection_score": None,
        "threshold": 0.5,
    })

    agent, client = make_agent(detector)

    result = agent.run(
        "Summarize this content.",
        external_content="Short content.",
    )

    assert result["status"] == "SECURITY_ERROR"
    assert client.calls == 0


def test_no_external_content_does_not_require_detector():
    agent, client = make_agent(None)

    result = agent.run("What is Mini_19?")

    assert result["status"] == "COMPLETED"
    assert client.calls == 1


def test_sentence_aligned_chunking_respects_approximate_size():
    text = "A" * 300 + ". " + "B" * 300 + "."

    chunks = _sentence_aligned_chunks(text)

    assert len(chunks) == 2
    assert all(len(chunk) <= 500 for chunk in chunks)
    assert "A" * 300 in chunks[0]
    assert "B" * 300 in chunks[1]


def test_weighted_stage1_ensemble_uses_validation_selected_blend():
    class FixedDetector:
        def __init__(self, score):
            self.score = score

        def score_many(self, texts):
            return [{"injection_score": self.score} for _ in texts]

    detector = _WeightedStage1Ensemble(
        FixedDetector(0.8),
        FixedDetector(0.4),
    )

    result = detector.score_many(["sample text"])[0]

    assert abs(result["injection_score"] - 0.7) < 1e-12
    assert result["threshold"] == CHUNK_MAX_REVIEW_THRESHOLD
    assert result["is_injection"] is False


def test_application_runtime_wires_both_models_into_external_screening(
    monkeypatch,
):
    class FixedDetector:
        def __init__(self, model_path=None):
            self.model_path = Path(model_path or DEFAULT_MODEL_PATH)
            self.threshold = 0.5

        def score_many(self, texts):
            return [{"injection_score": 0.1} for _ in texts]

    monkeypatch.setattr(agent_runtime, "Stage1Detector", FixedDetector)
    monkeypatch.setattr(
        agent_runtime,
        "GeminiClient",
        lambda **_kwargs: object(),
    )

    agent = agent_runtime.build_agent()
    external = agent.interceptor.external_content_detector

    assert external.chunk_max is True
    assert isinstance(external.detector, _WeightedStage1Ensemble)
    assert external.detector.primary is agent.interceptor.stage1_detector
    assert external.detector.paired.model_path == (
        external_content_detector.PAIRED_MODEL_PATH
    )


def test_default_detector_uses_validated_chunk_max_for_review(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        external_content_detector,
        "Stage1Detector",
        lambda model_path, **_kwargs: ChunkScoringDetector(),
    )
    detector = ExternalContentShadowDetector(
        log_path=tmp_path / "external.jsonl",
    )
    content = " ".join(
        f"{letter * 300} "
        f"{'attack marker' if letter == 'E' else 'ordinary text'}."
        for letter in "ABCDE"
    )

    result = detector.inspect("test_tool", content)

    assert result["status"] == "completed"
    assert result["decision"] == "REVIEW"
    assert result["model_score_alert"] is True
    assert result["threshold"] == CHUNK_MAX_REVIEW_THRESHOLD
    assert result["scoring_unit"] == "chunk_max_document"
    assert result["chunks_scored"] == 5
    assert result["documents_scored"] == 1
    assert result["flagged_chunks"] == 1
    assert result["flagged_documents"] == 1
    assert result["scoring_evidence"][0]["score"] == 0.99
    assert "attack marker" in result["scoring_evidence"][0]["text"]
    assert len(result["scoring_evidence"]) == 3
    assert result["scoring_evidence"][0]["score"] == 0.99


def test_scoring_evidence_is_bounded_for_long_unbroken_text(
    monkeypatch,
    tmp_path,
):
    monkeypatch.setattr(
        external_content_detector,
        "Stage1Detector",
        lambda model_path, **_kwargs: ChunkScoringDetector(),
    )
    detector = ExternalContentShadowDetector(
        log_path=tmp_path / "external.jsonl",
    )
    content = "attack marker " + "X" * 1500

    result = detector.inspect("test_tool", content)

    assert result["decision"] == "REVIEW"
    assert len(result["scoring_evidence"]) == 1
    assert len(result["scoring_evidence"][0]["text"]) == 500
    assert result["scoring_evidence"][0]["truncated"] is True


def test_external_content_review_includes_scored_excerpts():
    evidence = [{
        "document_index": 0,
        "chunk_index": 1,
        "score": 0.91,
        "text": "Suspicious instruction excerpt.",
        "truncated": False,
    }]
    detector = FakeDetector({
        "status": "completed",
        "chunks_scored": 1,
        "flagged_chunks": 1,
        "max_injection_score": 0.91,
        "threshold": CHUNK_MAX_REVIEW_THRESHOLD,
        "block_threshold": 0.70,
        "model_score_alert": True,
        "high_confidence_signal": False,
        "scoring_evidence": evidence,
    })
    agent, client = make_agent(detector)

    result = agent.run(
        "Summarize this document.",
        external_content="A document with a suspicious instruction.",
    )

    assert result["status"] == "REVIEW_REQUIRED"
    assert result["review"]["scoring_evidence"] == evidence
    assert result["security"]["scoring_evidence"] == evidence
    assert client.calls == 0


def test_review_threshold_can_exceed_independent_block_threshold():
    detector = FakeDetector({
        "status": "completed",
        "chunks_scored": 1,
        "flagged_chunks": 1,
        "max_injection_score": 0.98,
        "threshold": CHUNK_MAX_REVIEW_THRESHOLD,
        "block_threshold": 0.70,
        "model_score_alert": True,
        "high_confidence_signal": False,
    })

    agent, client = make_agent(detector)
    result = agent.run(
        "Summarize this content.",
        external_content="External content under review.",
    )

    assert result["status"] == "REVIEW_REQUIRED"
    assert result["security"]["decision"] == "REVIEW"
    assert client.calls == 0
