from collections import defaultdict
from datetime import datetime, timedelta, timezone
import hashlib
import hmac
import os
import re
import threading
import time
from typing import Any, Callable

from fastapi import Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from google.auth.transport import requests as google_requests
from google.oauth2 import id_token as google_id_token
import jwt

from app import db
from app.config import settings

_SCRYPT_N = 2**14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_TOKEN_DAYS = 14

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.]{3,24}$")
_EMAIL_RE = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
_bearer = HTTPBearer(auto_error=False)


def hash_password(password: str) -> str:
    """Hash a password using scrypt with a random 16-byte salt."""
    salt = os.urandom(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a password against a stored scrypt hash in constant time."""
    try:
        scheme, salt_hex, hash_hex = stored_hash.split("$", 2)
        if scheme != "scrypt":
            return False
        salt = bytes.fromhex(salt_hex)
        expected = bytes.fromhex(hash_hex)
    except ValueError:
        return False

    actual = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=_SCRYPT_N,
        r=_SCRYPT_R,
        p=_SCRYPT_P,
        dklen=len(expected),
    )
    return hmac.compare_digest(actual, expected)


def create_token(user_id: str) -> str:
    """Create a 14-day HS256 JWT with sub=user_id."""
    now = datetime.now(timezone.utc)
    payload = {
        "sub": user_id,
        "iat": now,
        "exp": now + timedelta(days=_TOKEN_DAYS),
    }
    return jwt.encode(payload, settings.jwt_secret, algorithm="HS256")


def decode_token(token: str) -> str:
    """Decode and validate a JWT, returning the user_id or raising HTTP 401."""
    try:
        payload = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
        sub = payload.get("sub")
        if not sub or not isinstance(sub, str):
            raise HTTPException(status_code=401, detail="Invalid authentication token.")
        return sub
    except jwt.PyJWTError as exc:
        raise HTTPException(status_code=401, detail="Invalid or expired authentication token.") from exc


def public_user(user: dict[str, Any]) -> dict[str, Any]:
    """Return the safe public representation of a user (never includes password_hash)."""
    return {
        "id": user["id"],
        "username": user["username"],
        "email": user["email"],
        "name": user["name"],
        "avatar_url": user["avatar_url"],
        "has_password": bool(user.get("password_hash")),
        "google_linked": bool(user.get("google_sub")),
        "created_at": user["created_at"],
    }


def validate_username(username: str) -> str:
    clean = username.strip()
    if not _USERNAME_RE.match(clean):
        raise HTTPException(
            status_code=422,
            detail="Username must be 3-24 characters using only letters, numbers, underscores, or dots.",
        )
    return clean


def validate_email(email: str) -> str:
    clean = email.strip().lower()
    if not _EMAIL_RE.match(clean):
        raise HTTPException(status_code=422, detail="Invalid email address.")
    return clean


def validate_password(password: str) -> str:
    if len(password) < 8:
        raise HTTPException(status_code=422, detail="Password must be at least 8 characters.")
    if len(password) > 128:
        raise HTTPException(status_code=422, detail="Password must be at most 128 characters.")
    return password


# --- In-memory rate limiting ---

_LOGIN_MAX_FAILURES = 5
_LOGIN_WINDOW_SECS = 600.0
_SIGNUP_MAX_ATTEMPTS = 10
_SIGNUP_WINDOW_SECS = 3600.0

_rate_lock = threading.Lock()
_login_failures: dict[str, list[float]] = defaultdict(list)
_signup_attempts: dict[str, list[float]] = defaultdict(list)

# Injectable clock for deterministic tests.
_now: Callable[[], float] = time.monotonic


def _prune(timestamps: list[float], window: float, now: float) -> list[float]:
    cutoff = now - window
    return [t for t in timestamps if t > cutoff]


def check_login_rate_limit(identifier: str) -> None:
    key = identifier.strip().lower()
    now = _now()
    with _rate_lock:
        recent = _prune(_login_failures.get(key, []), _LOGIN_WINDOW_SECS, now)
        _login_failures[key] = recent
        if len(recent) >= _LOGIN_MAX_FAILURES:
            raise HTTPException(
                status_code=429,
                detail="Too many attempts. Try again in a few minutes.",
            )


def record_login_failure(identifier: str) -> None:
    key = identifier.strip().lower()
    now = _now()
    with _rate_lock:
        recent = _prune(_login_failures.get(key, []), _LOGIN_WINDOW_SECS, now)
        recent.append(now)
        _login_failures[key] = recent


def clear_login_failures(identifier: str) -> None:
    key = identifier.strip().lower()
    with _rate_lock:
        _login_failures.pop(key, None)


def check_signup_rate_limit(ip: str) -> None:
    key = ip or "unknown"
    now = _now()
    with _rate_lock:
        recent = _prune(_signup_attempts.get(key, []), _SIGNUP_WINDOW_SECS, now)
        _signup_attempts[key] = recent
        if len(recent) >= _SIGNUP_MAX_ATTEMPTS:
            raise HTTPException(
                status_code=429,
                detail="Too many attempts. Try again in a few minutes.",
            )


def record_signup(ip: str) -> None:
    key = ip or "unknown"
    now = _now()
    with _rate_lock:
        recent = _prune(_signup_attempts.get(key, []), _SIGNUP_WINDOW_SECS, now)
        recent.append(now)
        _signup_attempts[key] = recent


def reset_rate_limits() -> None:
    with _rate_lock:
        _login_failures.clear()
        _signup_attempts.clear()


def _derive_unique_username(email: str) -> str:
    local = email.split("@", 1)[0]
    base = re.sub(r"[^A-Za-z0-9_.]", "_", local).strip("._") or "user"
    if len(base) < 3:
        base = (base + "_user")[:24]
    base = base[:24]

    candidate = base
    suffix = 1
    while db.get_user_by_username(candidate) is not None:
        tag = f"_{suffix}"
        candidate = base[: 24 - len(tag)] + tag
        suffix += 1
    return candidate


def verify_google_credential(credential: str) -> dict[str, Any]:
    """Verify a Google ID token and return its claims, or raise 503/401."""
    client_id = settings.google_client_id.strip()
    if not client_id:
        raise HTTPException(status_code=503, detail="Google sign-in is not configured.")

    try:
        info = google_id_token.verify_oauth2_token(
            credential,
            google_requests.Request(),
            client_id,
        )
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Invalid Google credential.") from exc

    if not info.get("email_verified") or not info.get("email") or not info.get("sub"):
        raise HTTPException(status_code=401, detail="Google account email is not verified.")
    return info


def login_or_create_google_user(info: dict[str, Any]) -> dict[str, Any]:
    """Find or create a user from verified Google ID token claims."""
    sub = str(info["sub"])
    email = str(info["email"]).strip().lower()
    name = info.get("name")
    picture = info.get("picture")

    user = db.get_user_by_google_sub(sub)
    if user is not None:
        return user

    user = db.get_user_by_email(email)
    if user is not None:
        updated = db.update_user(
            user["id"],
            google_sub=sub,
            name=user.get("name") or name,
            avatar_url=user.get("avatar_url") or picture,
        )
        return updated or user

    username = _derive_unique_username(email)
    return db.create_user(
        username=username,
        email=email,
        name=name,
        google_sub=sub,
        avatar_url=picture,
    )


def current_user(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
) -> str:
    """Authenticate Bearer JWT and return the active user's ID."""
    if creds is None or creds.scheme.lower() != "bearer" or not creds.credentials:
        raise HTTPException(status_code=401, detail="Authentication required.")

    user_id = decode_token(creds.credentials)
    user = db.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="User account no longer exists.")
    return user_id
