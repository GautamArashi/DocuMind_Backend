import secrets
from pathlib import Path
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_DIR = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Application settings loaded from backend/.env and environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        env_ignore_empty=True,
        extra="ignore",
    )

    gemini_api_key: str = ""
    gemini_model: str = "gemini-3.8-flash"
    gemini_fallback_model: str = ""
    embed_model: str = "gemini-embedding-001"
    gemini_embed_fallback_model: str = ""
    jwt_secret: str = ""
    google_client_id: str = ""
    data_dir: Path = BACKEND_DIR / "data"
    max_upload_mb: int = 50
    chunk_chars: int = 900
    chunk_overlap: int = 150
    top_k: int = 8
    cors_origins: str = "http://localhost:5173"

    @property
    def cors_origin_list(self) -> list[str]:
        return [o.strip() for o in self.cors_origins.split(",") if o.strip()]


settings = Settings()


def ensure_runtime_dirs_and_secret(cfg: Settings = settings) -> None:
    """Create data subdirectories and persist an auto-generated JWT secret if unset."""
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    (cfg.data_dir / "files").mkdir(parents=True, exist_ok=True)
    (cfg.data_dir / "sources").mkdir(parents=True, exist_ok=True)

    if not cfg.jwt_secret:
        secret_file = cfg.data_dir / ".jwt_secret"
        if secret_file.exists():
            existing = secret_file.read_text(encoding="utf-8").strip()
            if existing:
                cfg.jwt_secret = existing
                return
        generated = secrets.token_urlsafe(48)
        secret_file.write_text(generated, encoding="utf-8")
        cfg.jwt_secret = generated
