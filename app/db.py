import json
import random
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from typing import Any

from app.config import settings

_lock = threading.Lock()

NOTEBOOK_EMOJIS = ("📓", "📘", "📗", "📕", "📙", "🧠", "✨", "🔬")


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _connect() -> sqlite3.Connection:
    conn = sqlite3.connect(str(settings.data_dir / "documind.db"), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    rows = conn.execute(f"PRAGMA table_info({table})").fetchall()
    return {r["name"] for r in rows}


def init_db() -> None:
    """Create SQLite tables, run idempotent migrations, and backfill legacy rows."""
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    with _lock:
        conn = _connect()
        try:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id TEXT PRIMARY KEY,
                    username TEXT UNIQUE COLLATE NOCASE,
                    email TEXT UNIQUE COLLATE NOCASE,
                    name TEXT,
                    password_hash TEXT,
                    google_sub TEXT UNIQUE,
                    avatar_url TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS notebooks (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    title TEXT NOT NULL,
                    emoji TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_notebooks_user ON notebooks(user_id, updated_at);

                CREATE TABLE IF NOT EXISTS sources (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    notebook_id TEXT,
                    name TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    units INTEGER NOT NULL,
                    chunks INTEGER NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_sources_user ON sources(user_id, created_at);

                CREATE TABLE IF NOT EXISTS studio_items (
                    id TEXT PRIMARY KEY,
                    user_id TEXT NOT NULL,
                    notebook_id TEXT,
                    kind TEXT NOT NULL,
                    title TEXT NOT NULL,
                    source_names TEXT NOT NULL,
                    payload TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_studio_user ON studio_items(user_id, created_at);

                CREATE TABLE IF NOT EXISTS chat_messages (
                    id TEXT PRIMARY KEY,
                    notebook_id TEXT NOT NULL,
                    user_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    citations TEXT NOT NULL,
                    created_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS idx_chat_messages_nb ON chat_messages(notebook_id, user_id, created_at);
                """
            )

            # Idempotent ALTER TABLE for existing databases created before notebooks.
            if "notebook_id" not in _table_columns(conn, "sources"):
                conn.execute("ALTER TABLE sources ADD COLUMN notebook_id TEXT")
            if "notebook_id" not in _table_columns(conn, "studio_items"):
                conn.execute("ALTER TABLE studio_items ADD COLUMN notebook_id TEXT")

            conn.execute("CREATE INDEX IF NOT EXISTS idx_sources_notebook ON sources(notebook_id)")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_studio_notebook ON studio_items(notebook_id)")

            # Startup migration: assign orphan sources / studio_items to "My first notebook".
            orphan_rows = conn.execute(
                """
                SELECT DISTINCT user_id FROM sources WHERE notebook_id IS NULL
                UNION
                SELECT DISTINCT user_id FROM studio_items WHERE notebook_id IS NULL
                """
            ).fetchall()

            for row in orphan_rows:
                uid = row["user_id"]
                nb_id = uuid.uuid4().hex
                now = _now_iso()
                conn.execute(
                    """
                    INSERT INTO notebooks (id, user_id, title, emoji, created_at, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (nb_id, uid, "My first notebook", "📓", now, now),
                )
                conn.execute(
                    "UPDATE sources SET notebook_id = ? WHERE user_id = ? AND notebook_id IS NULL",
                    (nb_id, uid),
                )
                conn.execute(
                    "UPDATE studio_items SET notebook_id = ? WHERE user_id = ? AND notebook_id IS NULL",
                    (nb_id, uid),
                )

            conn.commit()
        finally:
            conn.close()


# --- Users ---


def create_user(
    username: str,
    email: str,
    name: str | None = None,
    password_hash: str | None = None,
    google_sub: str | None = None,
    avatar_url: str | None = None,
) -> dict[str, Any]:
    uid = uuid.uuid4().hex
    clean_email = email.strip().lower()
    created_at = _now_iso()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO users (id, username, email, name, password_hash, google_sub, avatar_url, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (uid, username, clean_email, name, password_hash, google_sub, avatar_url, created_at),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": uid,
        "username": username,
        "email": clean_email,
        "name": name,
        "password_hash": password_hash,
        "google_sub": google_sub,
        "avatar_url": avatar_url,
        "created_at": created_at,
    }


def _get_user_by(column: str, value: str) -> dict[str, Any] | None:
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(f"SELECT * FROM users WHERE {column} = ?", (value,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def get_user_by_id(user_id: str) -> dict[str, Any] | None:
    return _get_user_by("id", user_id)


def get_user_by_username(username: str) -> dict[str, Any] | None:
    return _get_user_by("username", username)


def get_user_by_email(email: str) -> dict[str, Any] | None:
    return _get_user_by("email", email.strip().lower())


def get_user_by_google_sub(google_sub: str) -> dict[str, Any] | None:
    return _get_user_by("google_sub", google_sub)


_UPDATABLE_USER_FIELDS = {"username", "email", "name", "password_hash", "google_sub", "avatar_url"}


def update_user(user_id: str, **fields: Any) -> dict[str, Any] | None:
    updates = {k: v for k, v in fields.items() if k in _UPDATABLE_USER_FIELDS}
    if not updates:
        return get_user_by_id(user_id)
    if "email" in updates and updates["email"] is not None:
        updates["email"] = updates["email"].strip().lower()

    assignments = ", ".join(f"{col} = ?" for col in updates)
    values = list(updates.values()) + [user_id]
    with _lock:
        conn = _connect()
        try:
            conn.execute(f"UPDATE users SET {assignments} WHERE id = ?", values)
            conn.commit()
            row = conn.execute("SELECT * FROM users WHERE id = ?", (user_id,)).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def delete_user(user_id: str) -> bool:
    with _lock:
        conn = _connect()
        try:
            conn.execute("DELETE FROM chat_messages WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM studio_items WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM sources WHERE user_id = ?", (user_id,))
            conn.execute("DELETE FROM notebooks WHERE user_id = ?", (user_id,))
            cur = conn.execute("DELETE FROM users WHERE id = ?", (user_id,))
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


def get_user_stats(user_id: str) -> dict[str, int]:
    with _lock:
        conn = _connect()
        try:
            src_count = conn.execute(
                "SELECT COUNT(*) FROM sources WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            studio_count = conn.execute(
                "SELECT COUNT(*) FROM studio_items WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            quiz_count = conn.execute(
                "SELECT COUNT(*) FROM studio_items WHERE user_id = ? AND kind = 'quiz'",
                (user_id,),
            ).fetchone()[0]
            notebook_count = conn.execute(
                "SELECT COUNT(*) FROM notebooks WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            return {
                "sources": int(src_count),
                "quizzes": int(quiz_count),
                "studio_items": int(studio_count),
                "notebooks": int(notebook_count),
            }
        finally:
            conn.close()


# --- Notebooks ---


def _enrich_notebook(conn: sqlite3.Connection, row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    nb_id = d["id"]
    uid = d["user_id"]

    src_rows = conn.execute(
        """
        SELECT name, kind FROM sources
        WHERE notebook_id = ? AND user_id = ?
        ORDER BY created_at DESC, rowid DESC
        """,
        (nb_id, uid),
    ).fetchall()
    output_count = conn.execute(
        "SELECT COUNT(*) FROM studio_items WHERE notebook_id = ? AND user_id = ?",
        (nb_id, uid),
    ).fetchone()[0]
    message_count = conn.execute(
        "SELECT COUNT(*) FROM chat_messages WHERE notebook_id = ? AND user_id = ?",
        (nb_id, uid),
    ).fetchone()[0]

    kinds: list[str] = []
    for r in src_rows:
        k = r["kind"]
        if k not in kinds:
            kinds.append(k)
            if len(kinds) >= 4:
                break

    d["source_count"] = len(src_rows)
    d["output_count"] = int(output_count)
    d["message_count"] = int(message_count)
    d["source_kinds"] = kinds
    d["preview_sources"] = [r["name"] for r in src_rows[:2]]
    return d


def create_notebook(
    user_id: str,
    title: str = "Untitled notebook",
    emoji: str | None = None,
) -> dict[str, Any]:
    nb_id = uuid.uuid4().hex
    clean_title = (title or "").strip() or "Untitled notebook"
    chosen_emoji = emoji or random.choice(NOTEBOOK_EMOJIS)
    now = _now_iso()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO notebooks (id, user_id, title, emoji, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (nb_id, user_id, clean_title, chosen_emoji, now, now),
            )
            conn.commit()
            row = conn.execute("SELECT * FROM notebooks WHERE id = ?", (nb_id,)).fetchone()
            return _enrich_notebook(conn, row)
        finally:
            conn.close()


def list_notebooks(user_id: str) -> list[dict[str, Any]]:
    with _lock:
        conn = _connect()
        try:
            rows = conn.execute(
                "SELECT * FROM notebooks WHERE user_id = ? ORDER BY updated_at DESC, rowid DESC",
                (user_id,),
            ).fetchall()
            return [_enrich_notebook(conn, r) for r in rows]
        finally:
            conn.close()


def get_notebook(user_id: str, notebook_id: str) -> dict[str, Any] | None:
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM notebooks WHERE id = ? AND user_id = ?",
                (notebook_id, user_id),
            ).fetchone()
            return _enrich_notebook(conn, row) if row else None
        finally:
            conn.close()


def get_latest_notebook(user_id: str) -> dict[str, Any] | None:
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM notebooks WHERE user_id = ? ORDER BY updated_at DESC, rowid DESC LIMIT 1",
                (user_id,),
            ).fetchone()
            return _enrich_notebook(conn, row) if row else None
        finally:
            conn.close()


def get_or_create_default_notebook(user_id: str) -> dict[str, Any]:
    existing = get_latest_notebook(user_id)
    if existing is not None:
        return existing
    return create_notebook(user_id, title="My first notebook", emoji="📓")


def update_notebook(
    user_id: str,
    notebook_id: str,
    title: str | None = None,
    emoji: str | None = None,
) -> dict[str, Any] | None:
    updates: dict[str, str] = {}
    if title is not None:
        updates["title"] = title
    if emoji is not None:
        updates["emoji"] = emoji

    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM notebooks WHERE id = ? AND user_id = ?",
                (notebook_id, user_id),
            ).fetchone()
            if row is None:
                return None
            if updates:
                updates["updated_at"] = _now_iso()
                assignments = ", ".join(f"{col} = ?" for col in updates)
                values = list(updates.values()) + [notebook_id, user_id]
                conn.execute(
                    f"UPDATE notebooks SET {assignments} WHERE id = ? AND user_id = ?",
                    values,
                )
                conn.commit()
                row = conn.execute(
                    "SELECT * FROM notebooks WHERE id = ? AND user_id = ?",
                    (notebook_id, user_id),
                ).fetchone()
            return _enrich_notebook(conn, row)
        finally:
            conn.close()


def touch_notebook(user_id: str, notebook_id: str | None) -> None:
    if not notebook_id:
        return
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "UPDATE notebooks SET updated_at = ? WHERE id = ? AND user_id = ?",
                (_now_iso(), notebook_id, user_id),
            )
            conn.commit()
        finally:
            conn.close()


def delete_notebook(user_id: str, notebook_id: str) -> bool:
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                "DELETE FROM chat_messages WHERE notebook_id = ? AND user_id = ?",
                (notebook_id, user_id),
            )
            conn.execute(
                "DELETE FROM studio_items WHERE notebook_id = ? AND user_id = ?",
                (notebook_id, user_id),
            )
            conn.execute(
                "DELETE FROM sources WHERE notebook_id = ? AND user_id = ?",
                (notebook_id, user_id),
            )
            cur = conn.execute(
                "DELETE FROM notebooks WHERE id = ? AND user_id = ?",
                (notebook_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# --- Sources ---


def add_source(
    user_id: str,
    name: str,
    kind: str,
    units: int,
    chunks: int,
    size_bytes: int,
    source_id: str | None = None,
    notebook_id: str | None = None,
) -> dict[str, Any]:
    sid = source_id or uuid.uuid4().hex
    created_at = _now_iso()
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO sources (id, user_id, notebook_id, name, kind, units, chunks, size_bytes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (sid, user_id, notebook_id, name, kind, units, chunks, size_bytes, created_at),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": sid,
        "user_id": user_id,
        "notebook_id": notebook_id,
        "name": name,
        "kind": kind,
        "units": units,
        "chunks": chunks,
        "size_bytes": size_bytes,
        "created_at": created_at,
    }


def list_sources(user_id: str, notebook_id: str | None = None) -> list[dict[str, Any]]:
    with _lock:
        conn = _connect()
        try:
            if notebook_id is not None:
                rows = conn.execute(
                    "SELECT * FROM sources WHERE user_id = ? AND notebook_id = ? ORDER BY created_at DESC, rowid DESC",
                    (user_id, notebook_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM sources WHERE user_id = ? ORDER BY created_at DESC, rowid DESC",
                    (user_id,),
                ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()


def get_source(user_id: str, source_id: str) -> dict[str, Any] | None:
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM sources WHERE id = ? AND user_id = ?",
                (source_id, user_id),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()


def delete_source(user_id: str, source_id: str) -> bool:
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM sources WHERE id = ? AND user_id = ?",
                (source_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# --- Studio Items ---


def _row_to_studio(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["source_names"] = json.loads(d["source_names"])
    d["payload"] = json.loads(d["payload"])
    return d


def add_studio_item(
    user_id: str,
    kind: str,
    title: str,
    source_names: list[str],
    payload: Any,
    item_id: str | None = None,
    notebook_id: str | None = None,
) -> dict[str, Any]:
    iid = item_id or uuid.uuid4().hex
    created_at = _now_iso()
    source_names_json = json.dumps(source_names, ensure_ascii=False)
    payload_json = json.dumps(payload, ensure_ascii=False)
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO studio_items (id, user_id, notebook_id, kind, title, source_names, payload, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (iid, user_id, notebook_id, kind, title, source_names_json, payload_json, created_at),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": iid,
        "user_id": user_id,
        "notebook_id": notebook_id,
        "kind": kind,
        "title": title,
        "source_names": source_names,
        "payload": payload,
        "created_at": created_at,
    }


def list_studio_items(user_id: str, notebook_id: str | None = None) -> list[dict[str, Any]]:
    with _lock:
        conn = _connect()
        try:
            if notebook_id is not None:
                rows = conn.execute(
                    "SELECT * FROM studio_items WHERE user_id = ? AND notebook_id = ? ORDER BY created_at DESC, rowid DESC",
                    (user_id, notebook_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM studio_items WHERE user_id = ? ORDER BY created_at DESC, rowid DESC",
                    (user_id,),
                ).fetchall()
            return [_row_to_studio(r) for r in rows]
        finally:
            conn.close()


def get_studio_item(user_id: str, item_id: str) -> dict[str, Any] | None:
    with _lock:
        conn = _connect()
        try:
            row = conn.execute(
                "SELECT * FROM studio_items WHERE id = ? AND user_id = ?",
                (item_id, user_id),
            ).fetchone()
            return _row_to_studio(row) if row else None
        finally:
            conn.close()


def delete_studio_item(user_id: str, item_id: str) -> bool:
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM studio_items WHERE id = ? AND user_id = ?",
                (item_id, user_id),
            )
            conn.commit()
            return cur.rowcount > 0
        finally:
            conn.close()


# --- Chat Messages ---


def _row_to_message(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["citations"] = json.loads(d["citations"])
    return d


def add_chat_message(
    user_id: str,
    notebook_id: str,
    role: str,
    content: str,
    citations: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    mid = uuid.uuid4().hex
    created_at = _now_iso()
    citations_list = citations or []
    citations_json = json.dumps(citations_list, ensure_ascii=False)
    with _lock:
        conn = _connect()
        try:
            conn.execute(
                """
                INSERT INTO chat_messages (id, notebook_id, user_id, role, content, citations, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (mid, notebook_id, user_id, role, content, citations_json, created_at),
            )
            conn.commit()
        finally:
            conn.close()
    return {
        "id": mid,
        "notebook_id": notebook_id,
        "user_id": user_id,
        "role": role,
        "content": content,
        "citations": citations_list,
        "created_at": created_at,
    }


def list_chat_messages(user_id: str, notebook_id: str) -> list[dict[str, Any]]:
    with _lock:
        conn = _connect()
        try:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE notebook_id = ? AND user_id = ?
                ORDER BY created_at ASC, rowid ASC
                """,
                (notebook_id, user_id),
            ).fetchall()
            return [_row_to_message(r) for r in rows]
        finally:
            conn.close()


def clear_chat_messages(user_id: str, notebook_id: str) -> int:
    with _lock:
        conn = _connect()
        try:
            cur = conn.execute(
                "DELETE FROM chat_messages WHERE notebook_id = ? AND user_id = ?",
                (notebook_id, user_id),
            )
            conn.commit()
            return int(cur.rowcount)
        finally:
            conn.close()
