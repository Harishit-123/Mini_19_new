from types import SimpleNamespace

import pytest

from agent.llm_client import GeminiClient, GeminiUnavailableError


class ServiceUnavailable(RuntimeError):
    code = 503


def make_client(fake_models):
    client = GeminiClient.__new__(GeminiClient)
    client.client = SimpleNamespace(models=fake_models)
    client.model = "test-model"
    client.max_attempts = 5
    return client


def test_gemini_retries_temporary_503_and_recovers(monkeypatch):
    class Models:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **_kwargs):
            self.calls += 1
            if self.calls < 5:
                raise ServiceUnavailable("temporary")
            return SimpleNamespace(text='{"type":"final","response":"ok"}')

    models = Models()
    monkeypatch.setattr("agent.llm_client.time.sleep", lambda _delay: None)
    result = make_client(models).generate("hello")
    assert result == '{"type":"final","response":"ok"}'
    assert models.calls == 5


def test_gemini_reports_persistent_503_after_all_retries(monkeypatch):
    class Models:
        def __init__(self):
            self.calls = 0

        def generate_content(self, **_kwargs):
            self.calls += 1
            raise ServiceUnavailable("temporary")

    models = Models()
    monkeypatch.setattr("agent.llm_client.time.sleep", lambda _delay: None)
    with pytest.raises(GeminiUnavailableError) as error:
        make_client(models).generate("hello")
    assert models.calls == 5
    assert error.value.status_code == 503
