import hashlib
import math
import os
import re
import tempfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

# Set DATA_DIR before importing app modules so Settings picks up the temp directory.
_TEST_DATA_DIR = Path(tempfile.mkdtemp(prefix="documind_test_"))
os.environ["DATA_DIR"] = str(_TEST_DATA_DIR)

from app import ai, auth  # noqa: E402
from app.main import app  # noqa: E402


def _fake_embed(texts: list[str], query: bool = False) -> list[list[float]]:
    """Deterministic 128-dim bag-of-words hashed embedding."""
    dim = 128
    vectors: list[list[float]] = []
    for text in texts:
        vec = [0.0] * dim
        tokens = re.findall(r"\w+", text.lower())
        for tok in tokens:
            idx = int.from_bytes(hashlib.sha256(tok.encode("utf-8")).digest()[:4], "big") % dim
            vec[idx] += 1.0
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        vectors.append([v / norm for v in vec])
    return vectors


def _fake_generate(prompt: str, system: str | None = None) -> str:
    return f"Stub response for: {prompt[:60]}"


def _fake_generate_json(prompt: str, system: str | None = None) -> dict:
    return {"stub": True, "prompt_preview": prompt[:60]}


@pytest.fixture(autouse=True)
def stub_ai(monkeypatch: pytest.MonkeyPatch) -> None:
    auth.reset_rate_limits()
    monkeypatch.setattr(ai, "embed", _fake_embed)
    monkeypatch.setattr(ai, "generate", _fake_generate)
    monkeypatch.setattr(ai, "generate_json", _fake_generate_json)


@pytest.fixture(scope="session")
def client() -> TestClient:
    with TestClient(app) as test_client:
        yield test_client


@pytest.fixture(scope="session")
def auth_headers(client: TestClient) -> dict[str, str]:
    resp = client.post(
        "/api/auth/signup",
        json={
            "username": "testuser",
            "email": "testuser@example.com",
            "password": "password123",
            "name": "Test User",
        },
    )
    assert resp.status_code == 200
    token = resp.json()["token"]
    return {"Authorization": f"Bearer {token}"}
