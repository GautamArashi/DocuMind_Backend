import logging
from types import SimpleNamespace

import pytest
from fastapi import HTTPException

from app import ai
from app.config import settings

# Capture the real functions before conftest's autouse stub_ai fixture runs.
_REAL_EMBED = ai.embed
_REAL_GENERATE = ai.generate
_REAL_GENERATE_JSON = ai.generate_json


class _FakeError(Exception):
    def __init__(self, message: str, code: int | None = None) -> None:
        super().__init__(message)
        self.code = code


class _FakeModels:
    def __init__(self, outcomes: list) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[str] = []

    def _next(self, model: str):
        self.calls.append(model)
        outcome = self._outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def generate_content(self, model: str, contents, config=None):
        return self._next(model)

    def embed_content(self, model: str, contents, config=None):
        return self._next(model)


class _FakeClient:
    def __init__(self, outcomes: list) -> None:
        self.models = _FakeModels(outcomes)


@pytest.fixture
def fake_ai_env(monkeypatch: pytest.MonkeyPatch):
    sleeps: list[float] = []
    monkeypatch.setattr(ai, "embed", _REAL_EMBED)
    monkeypatch.setattr(ai, "generate", _REAL_GENERATE)
    monkeypatch.setattr(ai, "generate_json", _REAL_GENERATE_JSON)
    monkeypatch.setattr(ai, "_sleep", lambda d: sleeps.append(d))
    monkeypatch.setattr(settings, "gemini_fallback_model", "")
    monkeypatch.setattr(settings, "gemini_embed_fallback_model", "")

    def install(outcomes: list) -> _FakeClient:
        client = _FakeClient(outcomes)
        monkeypatch.setattr(ai, "_get_client", lambda: client)
        return client

    return install, sleeps


def test_succeeds_after_two_503s(fake_ai_env) -> None:
    install, sleeps = fake_ai_env
    client = install(
        [
            _FakeError("Service Unavailable", code=503),
            _FakeError("UNAVAILABLE", code=503),
            SimpleNamespace(text="Recovered answer"),
        ]
    )

    result = ai.generate("Hello")
    assert result == "Recovered answer"
    assert len(client.models.calls) == 3
    assert len(sleeps) == 2
    assert 1.0 <= sleeps[0] <= 1.25
    assert 2.0 <= sleeps[1] <= 2.25


def test_no_fallback_returns_503_with_friendly_message(fake_ai_env) -> None:
    install, sleeps = fake_ai_env
    client = install([_FakeError("Service Unavailable", code=503) for _ in range(4)])

    with pytest.raises(HTTPException) as exc_info:
        ai.generate("Hello")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "The AI service is busy right now. Please try again in a few seconds."
    assert len(client.models.calls) == 4  # 4 attempts total on main model
    assert len(sleeps) == 3
    assert 1.0 <= sleeps[0] <= 1.25
    assert 2.0 <= sleeps[1] <= 2.25
    assert 4.0 <= sleeps[2] <= 4.25


def test_fallback_used_after_main_keeps_returning_503(fake_ai_env, monkeypatch: pytest.MonkeyPatch) -> None:
    install, sleeps = fake_ai_env
    monkeypatch.setattr(settings, "gemini_fallback_model", "gemini-2.5-flash")

    client = install(
        [
            _FakeError("Service Unavailable", code=503),
            _FakeError("Service Unavailable", code=503),
            _FakeError("Service Unavailable", code=503),
            _FakeError("Service Unavailable", code=503),
            _FakeError("UNAVAILABLE", code=503),  # fallback first try fails
            SimpleNamespace(text='```json\n{"ok": true}\n```'),  # fallback extra retry succeeds
        ]
    )

    result = ai.generate_json("Return JSON")
    assert result == {"ok": True}
    assert client.models.calls == [
        settings.gemini_model,
        settings.gemini_model,
        settings.gemini_model,
        settings.gemini_model,
        "gemini-2.5-flash",
        "gemini-2.5-flash",
    ]
    assert len(sleeps) == 4


def test_total_attempts_bounded_when_main_and_fallback_503(fake_ai_env, monkeypatch: pytest.MonkeyPatch) -> None:
    install, sleeps = fake_ai_env
    monkeypatch.setattr(settings, "gemini_fallback_model", "gemini-2.5-flash")

    client = install([_FakeError("UNAVAILABLE", code=503) for _ in range(10)])

    with pytest.raises(HTTPException) as exc_info:
        ai.generate("Hello")

    assert exc_info.value.status_code == 503
    assert exc_info.value.detail == "The AI service is busy right now. Please try again in a few seconds."
    # 4 attempts on main + 2 attempts on fallback = 6 total
    assert len(client.models.calls) == 6
    assert client.models.calls == [
        settings.gemini_model,
        settings.gemini_model,
        settings.gemini_model,
        settings.gemini_model,
        "gemini-2.5-flash",
        "gemini-2.5-flash",
    ]
    assert len(sleeps) == 4


def test_429_tries_fallback_once_then_raises_429(fake_ai_env, monkeypatch: pytest.MonkeyPatch) -> None:
    install, sleeps = fake_ai_env
    monkeypatch.setattr(settings, "gemini_fallback_model", "gemini-2.5-flash")

    client = install(
        [
            _FakeError("RESOURCE_EXHAUSTED", code=429),
            _FakeError("RESOURCE_EXHAUSTED", code=429),
        ]
    )

    with pytest.raises(HTTPException) as exc_info:
        ai.generate("Hello")

    assert exc_info.value.status_code == 429
    assert exc_info.value.detail == "AI usage limit reached. Please try again later."
    assert client.models.calls == [settings.gemini_model, "gemini-2.5-flash"]
    assert sleeps == []


def test_429_without_fallback_raises_429_no_retries(fake_ai_env) -> None:
    install, sleeps = fake_ai_env
    client = install([_FakeError("RESOURCE_EXHAUSTED")])

    with pytest.raises(HTTPException) as exc_info:
        ai.generate("Hello")

    assert exc_info.value.status_code == 429
    assert exc_info.value.detail == "AI usage limit reached. Please try again later."
    assert client.models.calls == [settings.gemini_model]
    assert sleeps == []


def test_429_succeeds_on_single_fallback_attempt(fake_ai_env, monkeypatch: pytest.MonkeyPatch) -> None:
    install, sleeps = fake_ai_env
    monkeypatch.setattr(settings, "gemini_fallback_model", "gemini-2.5-flash")

    client = install(
        [
            _FakeError("RESOURCE_EXHAUSTED", code=429),
            SimpleNamespace(text="Fallback answer"),
        ]
    )

    result = ai.generate("Hello")
    assert result == "Fallback answer"
    assert client.models.calls == [settings.gemini_model, "gemini-2.5-flash"]
    assert sleeps == []


@pytest.mark.parametrize("code", [400, 401, 403])
def test_does_not_retry_on_4xx_client_errors(fake_ai_env, code: int) -> None:
    install, sleeps = fake_ai_env
    client = install([_FakeError("Client error", code=code)])

    with pytest.raises(HTTPException) as exc_info:
        ai.generate("Hello")

    assert exc_info.value.status_code == 502
    assert len(client.models.calls) == 1
    assert sleeps == []


def test_does_not_retry_on_404_and_mentions_retired_model(fake_ai_env) -> None:
    install, sleeps = fake_ai_env
    client = install([_FakeError("Model not found", code=404)])

    with pytest.raises(HTTPException) as exc_info:
        ai.generate("Hello")

    assert exc_info.value.status_code == 502
    assert "retired" in exc_info.value.detail.lower()
    assert len(client.models.calls) == 1
    assert sleeps == []


def test_temporary_5xx_internal_and_connection_errors_retried(fake_ai_env) -> None:
    install, sleeps = fake_ai_env
    client = install(
        [
            _FakeError("Internal error", code=500),
            _FakeError("Bad Gateway", code=502),
            ConnectionError("Connection reset by peer"),
            SimpleNamespace(text="OK"),
        ]
    )

    assert ai.generate("Hello") == "OK"
    assert len(client.models.calls) == 4
    assert len(sleeps) == 3


def test_embed_shares_retry_and_optional_fallback(fake_ai_env, monkeypatch: pytest.MonkeyPatch) -> None:
    install, sleeps = fake_ai_env
    monkeypatch.setattr(settings, "gemini_embed_fallback_model", "text-embedding-004")
    client = install(
        [
            TimeoutError("Request timed out"),
            _FakeError("INTERNAL", code=500),
            _FakeError("Gateway Timeout", code=504),
            _FakeError("Service Unavailable", code=503),
            SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2])]),
        ]
    )

    vecs = ai.embed(["hello"])
    assert vecs == [[0.1, 0.2]]
    assert client.models.calls == [
        settings.embed_model,
        settings.embed_model,
        settings.embed_model,
        settings.embed_model,
        "text-embedding-004",
    ]
    assert len(sleeps) == 3


def test_get_client_disables_sdk_retries(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: dict = {}

    def fake_client(*, api_key: str, http_options):
        captured["api_key"] = api_key
        captured["http_options"] = http_options
        return "fake-client"

    monkeypatch.setattr(settings, "gemini_api_key", "test-key-value")
    monkeypatch.setattr(ai.genai, "Client", fake_client)

    client = ai._get_client()
    assert client == "fake-client"
    assert captured["http_options"].timeout == ai.SDK_TIMEOUT_MS
    assert captured["http_options"].retry_options.attempts == 1


def test_logs_model_attempts_and_fallback_without_secrets_or_prompt(
    fake_ai_env, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    install, _ = fake_ai_env
    monkeypatch.setattr(settings, "gemini_fallback_model", "gemini-2.5-flash")
    monkeypatch.setattr(settings, "gemini_api_key", "super-secret-api-key")

    install(
        [
            _FakeError("UNAVAILABLE", code=503),
            _FakeError("UNAVAILABLE", code=503),
            _FakeError("UNAVAILABLE", code=503),
            _FakeError("UNAVAILABLE", code=503),
            SimpleNamespace(text="Done"),
        ]
    )

    secret_prompt = "CONFIDENTIAL DOCUMENT TEXT 12345"
    with caplog.at_level(logging.INFO, logger=ai.__name__):
        assert ai.generate(secret_prompt) == "Done"

    combined = "\n".join(r.getMessage() for r in caplog.records)
    assert "gemini-2.5-flash" in combined
    assert "attempts=5" in combined
    assert "fallback=true" in combined
    assert secret_prompt not in combined
    assert "super-secret-api-key" not in combined
