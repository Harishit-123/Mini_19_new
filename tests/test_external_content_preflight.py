from agent.agent import Agent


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
