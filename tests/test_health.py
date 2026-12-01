from app.config import settings


def test_health(client):
    resp = client.get("/api/health")
    assert resp.status_code == 200
    data = resp.json()
    assert data["ok"] is True
    assert isinstance(data["ai_configured"], bool)

    # Verify startup created data_dir, subfolders, and persisted jwt_secret
    assert settings.data_dir.exists()
    assert (settings.data_dir / "files").is_dir()
    assert (settings.data_dir / "sources").is_dir()
    assert settings.jwt_secret
    if (settings.data_dir / ".jwt_secret").exists():
        assert (settings.data_dir / ".jwt_secret").read_text(encoding="utf-8").strip() == settings.jwt_secret
