from contextlib import asynccontextmanager
import json
import logging
from pathlib import Path
import shutil
import sqlite3
from typing import Literal
import uuid

from fastapi import Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

from app import ai, auth, db, ingest, services, store
from app.auth import current_user
from app.config import ensure_runtime_dirs_and_secret, settings

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger("documind")

UPLOAD_READ_CHUNK = 1024 * 1024  # 1 MiB


@asynccontextmanager
async def lifespan(_app: FastAPI):
    ensure_runtime_dirs_and_secret(settings)
    db.init_db()
    if not settings.gemini_api_key.strip():
        logger.warning("GEMINI_API_KEY is missing; AI endpoints will return 503.")
    if not settings.google_client_id.strip():
        logger.info("GOOGLE_CLIENT_ID is not configured; Google login is disabled.")
    yield


app = FastAPI(title="DocuMind AI", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origin_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(_request: Request, exc: RequestValidationError):
    parts = [err.get("msg", "Invalid input") for err in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": "; ".join(parts) or "Validation error."})


@app.exception_handler(Exception)
async def unhandled_exception_handler(_request: Request, _exc: Exception):
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={"detail": "Something went wrong on our side. Please try again."},
    )


class NotebookCreateIn(BaseModel):
    title: str | None = None
    emoji: str | None = None


class NotebookUpdateIn(BaseModel):
    title: str | None = None
    emoji: str | None = None


class TextSourceIn(BaseModel):
    title: str = ""
    text: str
    notebook_id: str | None = None


class ChatMessageIn(BaseModel):
    role: str
    content: str


class ChatIn(BaseModel):
    source_ids: list[str]
    question: str
    history: list[ChatMessageIn] = []
    language: Literal["auto", "en", "hi"] = "auto"
    notebook_id: str | None = None


class SignupIn(BaseModel):
    username: str
    email: str
    password: str
    name: str | None = None


class LoginIn(BaseModel):
    identifier: str
    password: str


class GoogleAuthIn(BaseModel):
    credential: str


class ProfileUpdateIn(BaseModel):
    name: str | None = None
    username: str | None = None


class PasswordChangeIn(BaseModel):
    current: str = ""
    new: str


class ChapterIn(BaseModel):
    title: str
    start: int
    end: int


class StudioIn(BaseModel):
    kind: str
    source_ids: list[str]
    language: Literal["auto", "en", "hi"] = "auto"
    count: int = 10
    difficulty: Literal["easy", "medium", "hard"] = "medium"
    topic: str = ""
    chapter: ChapterIn | None = None
    notebook_id: str | None = None


class SuggestionsIn(BaseModel):
    source_ids: list[str]
    language: Literal["auto", "en", "hi"] = "auto"
    notebook_id: str | None = None


def _units_path(source_id: str) -> Path:
    return settings.data_dir / "sources" / f"{source_id}.json"


def _pdf_path(source_id: str) -> Path:
    return settings.data_dir / "files" / f"{source_id}.pdf"


def _resolve_notebook(user_id: str, notebook_id: str | None) -> dict:
    if notebook_id is not None and notebook_id.strip():
        nb = db.get_notebook(user_id, notebook_id.strip())
        if nb is None:
            raise HTTPException(status_code=404, detail="Notebook not found.")
        return nb
    return db.get_or_create_default_notebook(user_id)


def _validate_sources_in_notebook(user_id: str, notebook_id: str, source_ids: list[str]) -> None:
    for sid in source_ids:
        src = db.get_source(user_id, sid)
        if src is not None and src.get("notebook_id") != notebook_id:
            raise HTTPException(
                status_code=422,
                detail="Selected sources don't belong to this notebook",
            )


def _maybe_auto_title(user_id: str, nb: dict, source_name: str, is_file: bool) -> None:
    if nb.get("title") == "Untitled notebook" and nb.get("source_count", 0) == 0:
        raw = Path(source_name).stem.strip() if is_file else source_name.strip()
        if not raw:
            raw = source_name.strip()
        new_title = raw[:80].strip()
        if new_title:
            db.update_notebook(user_id, nb["id"], title=new_title)
            return
    db.touch_notebook(user_id, nb["id"])


def _persist_source(
    user_id: str,
    name: str,
    kind: str,
    units: list[dict[str, str]],
    chunks: list[ingest.Chunk],
    vectors: list[list[float]],
    size_bytes: int,
    pdf_src: Path | None = None,
    notebook_id: str | None = None,
) -> dict:
    """Persist vectors, units JSON, optional PDF file, and DB row with rollback on failure."""
    source_id = uuid.uuid4().hex
    labels = [u["label"] for u in units]
    units_file = _units_path(source_id)
    pdf_dest = _pdf_path(source_id) if pdf_src is not None else None

    try:
        store.add_chunks(user_id, source_id, name, chunks, labels, vectors)
        units_file.write_text(json.dumps(units, ensure_ascii=False), encoding="utf-8")
        if pdf_src is not None and pdf_dest is not None:
            shutil.copyfile(pdf_src, pdf_dest)
        return db.add_source(
            user_id=user_id,
            name=name,
            kind=kind,
            units=len(units),
            chunks=len(chunks),
            size_bytes=size_bytes,
            source_id=source_id,
            notebook_id=notebook_id,
        )
    except Exception:
        store.delete_doc(user_id, source_id)
        units_file.unlink(missing_ok=True)
        if pdf_dest is not None:
            pdf_dest.unlink(missing_ok=True)
        raise


@app.get("/api/health")
def health() -> dict[str, bool]:
    return {
        "ok": True,
        "ai_configured": bool(settings.gemini_api_key.strip()),
    }


@app.get("/api/auth/config")
def auth_config():
    return {"google_client_id": settings.google_client_id.strip() or None}


@app.post("/api/auth/signup")
def signup(body: SignupIn, request: Request):
    client_ip = request.client.host if request.client else "unknown"
    auth.check_signup_rate_limit(client_ip)
    auth.record_signup(client_ip)

    username = auth.validate_username(body.username)
    email = auth.validate_email(body.email)
    password = auth.validate_password(body.password)

    if db.get_user_by_username(username) is not None:
        raise HTTPException(status_code=409, detail="Username is already taken.")
    if db.get_user_by_email(email) is not None:
        raise HTTPException(status_code=409, detail="Email is already registered.")

    pw_hash = auth.hash_password(password)
    name = body.name.strip() if body.name else None
    try:
        user = db.create_user(username=username, email=email, name=name, password_hash=pw_hash)
    except sqlite3.IntegrityError as exc:
        raise HTTPException(status_code=409, detail="Username or email already exists.") from exc

    return {"token": auth.create_token(user["id"]), "user": auth.public_user(user)}


@app.post("/api/auth/login")
def login(body: LoginIn):
    identifier = body.identifier.strip()
    auth.check_login_rate_limit(identifier)

    user = (
        db.get_user_by_email(identifier)
        if "@" in identifier
        else db.get_user_by_username(identifier)
    )
    if user is None:
        auth.record_login_failure(identifier)
        logger.info("Login failed user_id=unknown")
        raise HTTPException(status_code=401, detail="Invalid credentials.")
    if not user.get("password_hash"):
        auth.record_login_failure(identifier)
        logger.info("Login failed user_id=%s reason=google_only", user["id"])
        raise HTTPException(status_code=401, detail="This account uses Google sign-in.")
    if not auth.verify_password(body.password, user["password_hash"]):
        auth.record_login_failure(identifier)
        logger.info("Login failed user_id=%s", user["id"])
        raise HTTPException(status_code=401, detail="Invalid credentials.")

    auth.clear_login_failures(identifier)
    return {"token": auth.create_token(user["id"]), "user": auth.public_user(user)}


@app.post("/api/auth/google")
def google_auth(body: GoogleAuthIn):
    info = auth.verify_google_credential(body.credential)
    user = auth.login_or_create_google_user(info)
    return {"token": auth.create_token(user["id"]), "user": auth.public_user(user)}


@app.get("/api/me")
def get_me(user_id: str = Depends(current_user)):
    user = db.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="User account no longer exists.")
    return auth.public_user(user)


@app.patch("/api/me")
def update_me(body: ProfileUpdateIn, user_id: str = Depends(current_user)):
    updates: dict[str, str | None] = {}
    if body.username is not None:
        clean_username = auth.validate_username(body.username)
        existing = db.get_user_by_username(clean_username)
        if existing is not None and existing["id"] != user_id:
            raise HTTPException(status_code=409, detail="Username is already taken.")
        updates["username"] = clean_username
    if body.name is not None:
        updates["name"] = body.name.strip() or None

    user = db.update_user(user_id, **updates)
    if user is None:
        raise HTTPException(status_code=401, detail="User account no longer exists.")
    return auth.public_user(user)


@app.post("/api/me/password")
def change_password(body: PasswordChangeIn, user_id: str = Depends(current_user)):
    user = db.get_user_by_id(user_id)
    if user is None:
        raise HTTPException(status_code=401, detail="User account no longer exists.")

    new_pw = auth.validate_password(body.new)
    if user.get("password_hash"):
        if not body.current or not auth.verify_password(body.current, user["password_hash"]):
            raise HTTPException(status_code=401, detail="Current password is incorrect.")

    db.update_user(user_id, password_hash=auth.hash_password(new_pw))
    return {"ok": True}


@app.get("/api/me/stats")
def get_my_stats(user_id: str = Depends(current_user)):
    return db.get_user_stats(user_id)


@app.delete("/api/me")
def delete_me(user_id: str = Depends(current_user)):
    for src in db.list_sources(user_id):
        sid = src["id"]
        store.delete_doc(user_id, sid)
        _units_path(sid).unlink(missing_ok=True)
        _pdf_path(sid).unlink(missing_ok=True)
    db.delete_user(user_id)
    logger.info("Account deleted user_id=%s", user_id)
    return {"ok": True}


# --- Notebooks ---


@app.get("/api/notebooks")
def list_notebooks(user_id: str = Depends(current_user)):
    return db.list_notebooks(user_id)


@app.post("/api/notebooks")
def create_notebook(body: NotebookCreateIn | None = None, user_id: str = Depends(current_user)):
    raw_title = body.title if body is not None else None
    if raw_title is not None:
        clean_title = raw_title.strip()
        if clean_title and len(clean_title) > 80:
            raise HTTPException(status_code=422, detail="Notebook title must be at most 80 characters.")
        title = clean_title or "Untitled notebook"
    else:
        title = "Untitled notebook"

    raw_emoji = body.emoji.strip() if body and body.emoji else None
    if raw_emoji is not None and len(raw_emoji) > 16:
        raise HTTPException(status_code=422, detail="Invalid emoji.")

    nb = db.create_notebook(user_id=user_id, title=title, emoji=raw_emoji)
    logger.info("Notebook created user_id=%s notebook_id=%s", user_id, nb["id"])
    return nb


@app.get("/api/notebooks/{notebook_id}")
def get_notebook(notebook_id: str, user_id: str = Depends(current_user)):
    nb = db.get_notebook(user_id, notebook_id)
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found.")
    return nb


@app.patch("/api/notebooks/{notebook_id}")
def update_notebook(notebook_id: str, body: NotebookUpdateIn, user_id: str = Depends(current_user)):
    clean_title: str | None = None
    if body.title is not None:
        clean_title = body.title.strip()
        if not clean_title or len(clean_title) > 80:
            raise HTTPException(status_code=422, detail="Notebook title must be 1-80 characters.")

    clean_emoji: str | None = None
    if body.emoji is not None:
        clean_emoji = body.emoji.strip()
        if not clean_emoji or len(clean_emoji) > 16:
            raise HTTPException(status_code=422, detail="Invalid emoji.")

    nb = db.update_notebook(user_id, notebook_id, title=clean_title, emoji=clean_emoji)
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found.")
    return nb


@app.delete("/api/notebooks/{notebook_id}")
def delete_notebook(notebook_id: str, user_id: str = Depends(current_user)):
    nb = db.get_notebook(user_id, notebook_id)
    if nb is None:
        raise HTTPException(status_code=404, detail="Notebook not found.")

    for src in db.list_sources(user_id, notebook_id=notebook_id):
        sid = src["id"]
        store.delete_doc(user_id, sid)
        _units_path(sid).unlink(missing_ok=True)
        _pdf_path(sid).unlink(missing_ok=True)

    db.delete_notebook(user_id, notebook_id)
    logger.info("Notebook deleted user_id=%s notebook_id=%s", user_id, notebook_id)
    return {"ok": True, "id": notebook_id}


@app.get("/api/notebooks/{notebook_id}/messages")
def list_notebook_messages(notebook_id: str, user_id: str = Depends(current_user)):
    if db.get_notebook(user_id, notebook_id) is None:
        raise HTTPException(status_code=404, detail="Notebook not found.")
    return db.list_chat_messages(user_id, notebook_id)


@app.delete("/api/notebooks/{notebook_id}/messages")
def clear_notebook_messages(notebook_id: str, user_id: str = Depends(current_user)):
    if db.get_notebook(user_id, notebook_id) is None:
        raise HTTPException(status_code=404, detail="Notebook not found.")
    db.clear_chat_messages(user_id, notebook_id)
    return {"ok": True}


@app.post("/api/sources/upload")
async def upload_source(
    file: UploadFile = File(...),
    notebook_id: str | None = Form(None),
    user_id: str = Depends(current_user),
):
    nb = _resolve_notebook(user_id, notebook_id)
    safe_name = Path(file.filename or "upload").name.strip() or "upload"
    kind = ingest.kind_for(safe_name)

    max_bytes = settings.max_upload_mb * 1024 * 1024
    tmp_path = settings.data_dir / "files" / f"tmp_{uuid.uuid4().hex}{Path(safe_name).suffix}"
    size_bytes = 0

    try:
        with tmp_path.open("wb") as out:
            while True:
                chunk = await file.read(UPLOAD_READ_CHUNK)
                if not chunk:
                    break
                size_bytes += len(chunk)
                if size_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=f"File exceeds maximum upload size of {settings.max_upload_mb} MB.",
                    )
                out.write(chunk)

        units = ingest.extract(tmp_path, kind)
        chunks = ingest.chunk_units(units, kind, settings.chunk_chars, settings.chunk_overlap)
        vectors = ai.embed([c.text for c in chunks])
        src = _persist_source(
            user_id=user_id,
            name=safe_name,
            kind=kind,
            units=units,
            chunks=chunks,
            vectors=vectors,
            size_bytes=size_bytes,
            pdf_src=tmp_path if kind == "pdf" else None,
            notebook_id=nb["id"],
        )
        _maybe_auto_title(user_id, nb, safe_name, is_file=True)
        logger.info("Source uploaded user_id=%s source_id=%s kind=%s", user_id, src["id"], kind)
        return src
    finally:
        await file.close()
        tmp_path.unlink(missing_ok=True)


@app.post("/api/sources/text")
def create_text_source(
    body: TextSourceIn,
    user_id: str = Depends(current_user),
):
    nb = _resolve_notebook(user_id, body.notebook_id)
    units = ingest.extract_pasted_text(body.text)
    title = body.title.strip() or body.text.strip()[:40]
    chunks = ingest.chunk_units(units, "text", settings.chunk_chars, settings.chunk_overlap)
    vectors = ai.embed([c.text for c in chunks])
    size_bytes = len(body.text.encode("utf-8"))
    src = _persist_source(
        user_id=user_id,
        name=title,
        kind="text",
        units=units,
        chunks=chunks,
        vectors=vectors,
        size_bytes=size_bytes,
        notebook_id=nb["id"],
    )
    _maybe_auto_title(user_id, nb, title, is_file=False)
    logger.info("Source uploaded user_id=%s source_id=%s kind=text", user_id, src["id"])
    return src


@app.get("/api/sources")
def list_sources(notebook_id: str | None = None, user_id: str = Depends(current_user)):
    nb = _resolve_notebook(user_id, notebook_id)
    return db.list_sources(user_id, notebook_id=nb["id"])


@app.delete("/api/sources/{source_id}")
def delete_source(source_id: str, user_id: str = Depends(current_user)):
    src = db.get_source(user_id, source_id)
    if src is None:
        raise HTTPException(status_code=404, detail="Source not found.")

    store.delete_doc(user_id, source_id)
    _units_path(source_id).unlink(missing_ok=True)
    _pdf_path(source_id).unlink(missing_ok=True)
    db.delete_source(user_id, source_id)
    db.touch_notebook(user_id, src.get("notebook_id"))
    logger.info("Source deleted user_id=%s source_id=%s", user_id, source_id)
    return {"ok": True, "id": source_id}


@app.get("/api/sources/{source_id}/file")
def get_source_file(source_id: str, user_id: str = Depends(current_user)):
    src = db.get_source(user_id, source_id)
    if src is None:
        raise HTTPException(status_code=404, detail="Source not found.")

    pdf_file = _pdf_path(source_id)
    if not pdf_file.exists():
        raise HTTPException(status_code=404, detail="No stored file for this source.")

    return FileResponse(pdf_file, media_type="application/pdf", filename=src["name"])


@app.get("/api/sources/{source_id}/units/{n}")
def get_source_unit(source_id: str, n: int, user_id: str = Depends(current_user)):
    src = db.get_source(user_id, source_id)
    if src is None:
        raise HTTPException(status_code=404, detail="Source not found.")

    units_file = _units_path(source_id)
    if not units_file.exists():
        raise HTTPException(status_code=404, detail="Source units not found.")

    units = json.loads(units_file.read_text(encoding="utf-8"))
    if n < 1 or n > len(units):
        raise HTTPException(status_code=404, detail="Unit number out of range.")

    unit = units[n - 1]
    return {
        "n": n,
        "total": len(units),
        "label": unit["label"],
        "text": unit["text"],
    }


@app.get("/api/sources/{source_id}/outline")
def get_source_outline(source_id: str, user_id: str = Depends(current_user)):
    src = db.get_source(user_id, source_id)
    if src is None:
        raise HTTPException(status_code=404, detail="Source not found.")

    units_file = _units_path(source_id)
    if not units_file.exists():
        raise HTTPException(status_code=404, detail="Source units not found.")

    units = json.loads(units_file.read_text(encoding="utf-8"))
    if src["kind"] == "pdf":
        chapters = ingest.pdf_outline(_pdf_path(source_id), len(units))
        if chapters:
            return chapters

    # Fallback: group into blocks of 10 units titled by their labels.
    outline = []
    for start in range(1, len(units) + 1, 10):
        end = min(start + 9, len(units))
        start_label = units[start - 1]["label"]
        end_label = units[end - 1]["label"]
        title = f"{start_label} \u2013 {end_label}" if end > start else start_label
        outline.append({"title": title, "start": start, "end": end, "level": 1})
    return outline


@app.post("/api/chat")
def chat_endpoint(body: ChatIn, user_id: str = Depends(current_user)):
    nb = _resolve_notebook(user_id, body.notebook_id)
    _validate_sources_in_notebook(user_id, nb["id"], body.source_ids)
    result = services.chat(
        user_id=user_id,
        source_ids=body.source_ids,
        question=body.question,
        history=[m.model_dump() for m in body.history],
        language=body.language,
    )
    db.add_chat_message(user_id, nb["id"], "user", body.question.strip())
    db.add_chat_message(
        user_id,
        nb["id"],
        "assistant",
        result["answer"],
        citations=result.get("citations", []),
    )
    db.touch_notebook(user_id, nb["id"])
    return result


def _studio_title(kind: str, source_names: list[str], chapter: ChapterIn | None = None) -> str:
    extra = f" +{len(source_names) - 1}" if len(source_names) > 1 else ""
    if kind == "summary":
        chap = f" ({chapter.title})" if chapter is not None else ""
        return f"Summary: {source_names[0]}{extra}{chap}"
    if kind == "keypoints":
        return f"Key points: {source_names[0]}{extra}"
    if kind == "notes":
        return f"Study notes: {source_names[0]}{extra}"
    if kind == "compare":
        more = f" +{len(source_names) - 2}" if len(source_names) > 2 else ""
        return f"Comparison: {source_names[0]} vs {source_names[1]}{more}"
    return source_names[0]


@app.post("/api/studio")
def create_studio_item(body: StudioIn, user_id: str = Depends(current_user)):
    nb = _resolve_notebook(user_id, body.notebook_id)
    _validate_sources_in_notebook(user_id, nb["id"], body.source_ids)

    if body.kind == "quiz":
        payload = services.quiz(
            user_id=user_id,
            source_ids=body.source_ids,
            count=body.count,
            difficulty=body.difficulty,
            language=body.language,
            topic=body.topic,
        )
        title = payload["title"]
    elif body.kind == "summary":
        mode = "chapter" if body.chapter is not None else "full"
        payload = services.summarize(
            user_id=user_id,
            source_ids=body.source_ids,
            mode=mode,
            language=body.language,
            chapter=body.chapter.model_dump() if body.chapter else None,
        )
        title = ""
    elif body.kind in ("keypoints", "notes"):
        payload = services.summarize(
            user_id=user_id,
            source_ids=body.source_ids,
            mode=body.kind,
            language=body.language,
        )
        title = ""
    elif body.kind == "compare":
        payload = services.compare(
            user_id=user_id,
            source_ids=body.source_ids,
            topic=body.topic,
            language=body.language,
        )
        title = ""
    else:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown studio kind '{body.kind}'.",
        )

    source_names = [
        src["name"]
        for sid in body.source_ids
        if (src := db.get_source(user_id, sid)) is not None
    ]
    if not title:
        title = _studio_title(body.kind, source_names, body.chapter)

    item = db.add_studio_item(
        user_id=user_id,
        kind=body.kind,
        title=title,
        source_names=source_names,
        payload=payload,
        notebook_id=nb["id"],
    )
    db.touch_notebook(user_id, nb["id"])
    logger.info("Studio item generated user_id=%s item_id=%s kind=%s", user_id, item["id"], body.kind)
    return item


@app.get("/api/studio")
def list_studio_items(notebook_id: str | None = None, user_id: str = Depends(current_user)):
    nb = _resolve_notebook(user_id, notebook_id)
    return db.list_studio_items(user_id, notebook_id=nb["id"])


@app.get("/api/studio/{item_id}")
def get_studio_item(item_id: str, user_id: str = Depends(current_user)):
    item = db.get_studio_item(user_id, item_id)
    if item is None:
        raise HTTPException(status_code=404, detail="Studio item not found.")
    return item


@app.delete("/api/studio/{item_id}")
def delete_studio_item(item_id: str, user_id: str = Depends(current_user)):
    item = db.get_studio_item(user_id, item_id)
    if item is None or not db.delete_studio_item(user_id, item_id):
        raise HTTPException(status_code=404, detail="Studio item not found.")
    db.touch_notebook(user_id, item.get("notebook_id"))
    return {"ok": True, "id": item_id}


@app.post("/api/suggestions")
def suggest_questions(body: SuggestionsIn, user_id: str = Depends(current_user)):
    nb = _resolve_notebook(user_id, body.notebook_id)
    _validate_sources_in_notebook(user_id, nb["id"], body.source_ids)
    return services.suggestions(
        user_id=user_id,
        source_ids=body.source_ids,
        language=body.language,
    )
