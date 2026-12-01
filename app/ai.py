import json
import logging
import random
import re
import time
from typing import Any, Callable, TypeVar

from fastapi import HTTPException
from google import genai
from google.genai import types

from app.config import settings

try:
    import httpx

    _TIMEOUT_OR_CONN_ERRORS: tuple[type[BaseException], ...] = (
        TimeoutError,
        ConnectionError,
        httpx.TimeoutException,
        httpx.ConnectError,
    )
except ImportError:
    _TIMEOUT_OR_CONN_ERRORS = (TimeoutError, ConnectionError)

logger = logging.getLogger(__name__)

EMBED_BATCH_SIZE = 90
MAIN_MAX_ATTEMPTS = 4
FALLBACK_TEMP_MAX_ATTEMPTS = 2
SDK_TIMEOUT_MS = 15_000
MAX_TOTAL_SECONDS = 38.0

QUOTA_ERROR_DETAIL = "AI usage limit reached. Please try again later."
BUSY_ERROR_DETAIL = "The AI service is busy right now. Please try again in a few seconds."

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*\n?(.*?)\n?```$", re.DOTALL | re.IGNORECASE)
_NON_RETRYABLE_CODES = {400, 401, 403, 404}
_TEMPORARY_CODES = {500, 502, 503, 504}
_TEMPORARY_TOKENS = (
    "UNAVAILABLE",
    "INTERNAL",
    "TIMEOUT",
    "TIMED OUT",
    "CONNECTION ERROR",
    "CONNECTION RESET",
    "CONNECTION ABORTED",
    "CONNECTION REFUSED",
)

T = TypeVar("T")

# Injectable hooks so tests can run instantly without network or real sleeps.
_sleep: Callable[[float], None] = time.sleep


def _get_client() -> genai.Client:
    if not settings.gemini_api_key.strip():
        raise HTTPException(
            status_code=503,
            detail="Gemini API key is not configured. Set GEMINI_API_KEY in backend/.env.",
        )
    # Disable the SDK's built-in retry loop so retries are not multiplied and calls stay bounded.
    return genai.Client(
        api_key=settings.gemini_api_key,
        http_options=types.HttpOptions(
            timeout=SDK_TIMEOUT_MS,
            retry_options=types.HttpRetryOptions(attempts=1),
        ),
    )


def _strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    match = _CODE_FENCE_RE.match(cleaned)
    return match.group(1).strip() if match else cleaned


def _extract_status_code(exc: Exception) -> int | None:
    for attr in ("code", "status_code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        code = getattr(resp, "status_code", None)
        if isinstance(code, int):
            return code
    return None


def _classify_error(exc: Exception) -> str:
    code = _extract_status_code(exc)
    if code == 404:
        return "not_found"
    if code in _NON_RETRYABLE_CODES:
        return "non_retryable"
    if code == 429:
        return "quota"
    if code in _TEMPORARY_CODES:
        return "temporary"
    if isinstance(exc, _TIMEOUT_OR_CONN_ERRORS):
        return "temporary"

    msg = str(exc).upper()
    if "RESOURCE_EXHAUSTED" in msg or re.search(r"\b429\b", msg):
        return "quota"
    if re.search(r"\b404\b", msg):
        return "not_found"
    if re.search(r"\b(400|401|403)\b", msg):
        return "non_retryable"
    if any(tok in msg for tok in _TEMPORARY_TOKENS) or re.search(r"\b(500|502|503|504)\b", msg):
        return "temporary"
    return "non_retryable"


def _sleep_with_budget(delay: float, started: float) -> bool:
    """Sleep up to delay seconds within the overall call budget. Returns False if budget exhausted."""
    remaining = MAX_TOTAL_SECONDS - (time.monotonic() - started)
    if remaining <= 0:
        return False
    _sleep(min(delay, remaining))
    return True


def _call_with_retry(
    fn: Callable[[str], T],
    model: str,
    action: str,
    fallback_model: str | None = None,
) -> T:
    """Run a Gemini call with bounded retries on temporary errors, fast quota fallback, and logging."""
    fb = (fallback_model or "").strip()
    has_fallback = bool(fb and fb != model)
    started = time.monotonic()
    total_attempts = 0
    last_exc: Exception | None = None
    quota_hit = False

    for attempt in range(MAIN_MAX_ATTEMPTS):
        total_attempts += 1
        try:
            result = fn(model)
            logger.info("%s succeeded model=%s attempts=%d fallback=false", action, model, total_attempts)
            return result
        except HTTPException:
            raise
        except Exception as exc:
            last_exc = exc
            kind = _classify_error(exc)
            if kind == "not_found":
                logger.error("%s failed model=%s attempts=%d reason=not_found", action, model, total_attempts)
                raise HTTPException(
                    status_code=502,
                    detail=f"{action} failed: model '{model}' was not found (the configured model name may be retired).",
                ) from exc
            if kind == "non_retryable":
                logger.error("%s failed model=%s attempts=%d reason=non_retryable", action, model, total_attempts)
                raise HTTPException(status_code=502, detail=f"{action} failed: {exc}") from exc
            if kind == "quota":
                quota_hit = True
                break
            if attempt < MAIN_MAX_ATTEMPTS - 1:
                delay = (2 ** attempt) + random.uniform(0.0, 0.25)
                if not _sleep_with_budget(delay, started):
                    break

    if has_fallback:
        reason = "quota" if quota_hit else "temporary"
        logger.warning(
            "%s falling back model=%s fallback_model=%s after_attempts=%d reason=%s",
            action,
            model,
            fb,
            total_attempts,
            reason,
        )
        if quota_hit:
            total_attempts += 1
            try:
                result = fn(fb)
                logger.info("%s succeeded model=%s attempts=%d fallback=true", action, fb, total_attempts)
                return result
            except HTTPException:
                raise
            except Exception as exc:
                logger.error("%s fallback failed model=%s attempts=%d reason=quota", action, fb, total_attempts)
                raise HTTPException(status_code=429, detail=QUOTA_ERROR_DETAIL) from exc

        for fb_attempt in range(FALLBACK_TEMP_MAX_ATTEMPTS):
            total_attempts += 1
            try:
                result = fn(fb)
                logger.info("%s succeeded model=%s attempts=%d fallback=true", action, fb, total_attempts)
                return result
            except HTTPException:
                raise
            except Exception as exc:
                last_exc = exc
                kind = _classify_error(exc)
                if kind == "not_found":
                    logger.error("%s fallback failed model=%s attempts=%d reason=not_found", action, fb, total_attempts)
                    raise HTTPException(
                        status_code=502,
                        detail=f"{action} failed: model '{fb}' was not found (the configured model name may be retired).",
                    ) from exc
                if kind == "non_retryable":
                    logger.error(
                        "%s fallback failed model=%s attempts=%d reason=non_retryable", action, fb, total_attempts
                    )
                    raise HTTPException(status_code=502, detail=f"{action} failed: {exc}") from exc
                if kind == "quota":
                    logger.error("%s fallback failed model=%s attempts=%d reason=quota", action, fb, total_attempts)
                    raise HTTPException(status_code=429, detail=QUOTA_ERROR_DETAIL) from exc
                if fb_attempt < FALLBACK_TEMP_MAX_ATTEMPTS - 1:
                    delay = 1.0 + random.uniform(0.0, 0.25)
                    if not _sleep_with_budget(delay, started):
                        break

    if quota_hit:
        logger.error("%s failed model=%s attempts=%d reason=quota", action, model, total_attempts)
        raise HTTPException(status_code=429, detail=QUOTA_ERROR_DETAIL) from last_exc

    logger.error(
        "%s failed model=%s fallback=%s attempts=%d reason=temporary",
        action,
        model,
        fb or "none",
        total_attempts,
    )
    raise HTTPException(status_code=503, detail=BUSY_ERROR_DETAIL) from last_exc


def embed(texts: list[str], query: bool = False) -> list[list[float]]:
    """Embed texts in batches of 90 using RETRIEVAL_QUERY or RETRIEVAL_DOCUMENT."""
    if not texts:
        return []

    client = _get_client()
    task_type = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
    vectors: list[list[float]] = []

    for i in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[i : i + EMBED_BATCH_SIZE]
        resp = _call_with_retry(
            lambda m: client.models.embed_content(
                model=m,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            ),
            model=settings.embed_model,
            action="Gemini embedding",
            fallback_model=settings.gemini_embed_fallback_model,
        )
        vectors.extend([list(item.values) for item in resp.embeddings])
    return vectors


def generate(prompt: str, system: str | None = None) -> str:
    """Generate plain text from Gemini."""
    client = _get_client()
    config = types.GenerateContentConfig(system_instruction=system) if system else None

    resp = _call_with_retry(
        lambda m: client.models.generate_content(
            model=m,
            contents=prompt,
            config=config,
        ),
        model=settings.gemini_model,
        action="Gemini generation",
        fallback_model=settings.gemini_fallback_model,
    )
    return (resp.text or "").strip()


def generate_json(prompt: str, system: str | None = None) -> Any:
    """Generate and parse JSON from Gemini, stripping markdown code fences if present."""
    client = _get_client()
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        system_instruction=system,
    )

    resp = _call_with_retry(
        lambda m: client.models.generate_content(
            model=m,
            contents=prompt,
            config=config,
        ),
        model=settings.gemini_model,
        action="Gemini JSON generation",
        fallback_model=settings.gemini_fallback_model,
    )

    raw = _strip_code_fences(resp.text or "")
    try:
        return json.loads(raw)
    except json.JSONDecodeError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Gemini returned invalid JSON: {exc.msg}",
        ) from exc
