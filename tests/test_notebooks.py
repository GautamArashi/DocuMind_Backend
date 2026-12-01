import io
import json
import sqlite3
import time

import fitz
import pytest
from fastapi.testclient import TestClient

from app import ai, db, store
from app.config import settings


def _signup(client: TestClient, username: str, email: str) -> dict[str, str]:
    resp = client.post(
        "/api/auth/signup",
        json={
            "username": username,
            "email": email,
            "password": "password123",
            "name": username.title(),
        },
    )
    assert resp.status_code == 200
    return {"Authorization": f"Bearer {resp.json()['token']}"}


def _make_pdf_bytes(text: str = "Notebook test PDF content") -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_notebook_crud_and_auto_title(client: TestClient) -> None:
    headers = _signup(client, "nb_crud_user", "nb_crud@example.com")

    # Create with default title -> "Untitled notebook" + emoji from fixed list
    r1 = client.post("/api/notebooks", headers=headers, json={})
    assert r1.status_code == 200
    nb1 = r1.json()
    assert nb1["title"] == "Untitled notebook"
    assert nb1["emoji"] in db.NOTEBOOK_EMOJIS
    assert nb1["source_count"] == 0

    # Auto-title when first source is uploaded to "Untitled notebook"
    pdf_bytes = _make_pdf_bytes("Machine learning fundamentals")
    r_up = client.post(
        "/api/sources/upload",
        headers=headers,
        data={"notebook_id": nb1["id"]},
        files={"file": ("Deep Learning_Notes.v2.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    )
    assert r_up.status_code == 200
    nb1_after = client.get(f"/api/notebooks/{nb1['id']}", headers=headers).json()
    assert nb1_after["title"] == "Deep Learning_Notes.v2"
    assert nb1_after["source_count"] == 1
    assert nb1_after["source_kinds"] == ["pdf"]
    assert nb1_after["preview_sources"] == ["Deep Learning_Notes.v2.pdf"]

    # Create a second notebook and rename it
    r2 = client.post("/api/notebooks", headers=headers, json={"title": "  Physics 101  "})
    assert r2.status_code == 200
    nb2 = r2.json()
    assert nb2["title"] == "Physics 101"

    r_patch = client.patch(
        f"/api/notebooks/{nb2['id']}",
        headers=headers,
        json={"title": "Quantum Mechanics", "emoji": "🔬"},
    )
    assert r_patch.status_code == 200
    assert r_patch.json()["title"] == "Quantum Mechanics"
    assert r_patch.json()["emoji"] == "🔬"

    # Invalid title -> 422
    assert client.patch(f"/api/notebooks/{nb2['id']}", headers=headers, json={"title": "   "}).status_code == 422
    assert client.patch(f"/api/notebooks/{nb2['id']}", headers=headers, json={"title": "x" * 81}).status_code == 422

    # List newest-activity first
    listed = client.get("/api/notebooks", headers=headers).json()
    assert [n["id"] for n in listed[:2]] == [nb2["id"], nb1["id"]]


def test_delete_notebook_cascades(client: TestClient) -> None:
    headers = _signup(client, "nb_cascade_user", "nb_cascade@example.com")
    me = client.get("/api/me", headers=headers).json()
    user_id = me["id"]

    nb = client.post("/api/notebooks", headers=headers, json={"title": "Temp Notebook"}).json()
    nb_id = nb["id"]

    # Add PDF source
    pdf_bytes = _make_pdf_bytes("Cascade test content about thermodynamics.")
    src = client.post(
        "/api/sources/upload",
        headers=headers,
        data={"notebook_id": nb_id},
        files={"file": ("thermo.pdf", io.BytesIO(pdf_bytes), "application/pdf")},
    ).json()
    sid = src["id"]

    # Add studio item
    st = client.post(
        "/api/studio",
        headers=headers,
        json={"kind": "summary", "source_ids": [sid], "notebook_id": nb_id},
    )
    assert st.status_code == 200
    item_id = st.json()["id"]

    # Add chat message
    ch = client.post(
        "/api/chat",
        headers=headers,
        json={"source_ids": [sid], "question": "What is thermodynamics?", "notebook_id": nb_id},
    )
    assert ch.status_code == 200

    # Verify files and vectors exist before delete
    units_file = settings.data_dir / "sources" / f"{sid}.json"
    pdf_file = settings.data_dir / "files" / f"{sid}.pdf"
    assert units_file.exists()
    assert pdf_file.exists()
    assert store._collection().get(where={"$and": [{"user_id": user_id}, {"source_id": sid}]})["ids"]

    # Delete notebook
    r_del = client.delete(f"/api/notebooks/{nb_id}", headers=headers)
    assert r_del.status_code == 200

    # Verify everything is gone
    assert client.get(f"/api/notebooks/{nb_id}", headers=headers).status_code == 404
    assert not units_file.exists()
    assert not pdf_file.exists()
    assert store._collection().get(where={"$and": [{"user_id": user_id}, {"source_id": sid}]})["ids"] == []
    assert db.get_source(user_id, sid) is None
    assert db.get_studio_item(user_id, item_id) is None
    assert db.list_chat_messages(user_id, nb_id) == []


def test_startup_migration_assigns_orphan_rows(client: TestClient) -> None:
    headers = _signup(client, "nb_migrate_user", "nb_migrate@example.com")
    user_id = client.get("/api/me", headers=headers).json()["id"]

    # Insert orphan source and studio_item directly with notebook_id=NULL
    db.add_source(user_id=user_id, name="legacy.txt", kind="text", units=1, chunks=1, size_bytes=10, notebook_id=None)
    db.add_studio_item(
        user_id=user_id,
        kind="summary",
        title="Legacy Summary",
        source_names=["legacy.txt"],
        payload={"markdown": "hi"},
        notebook_id=None,
    )

    # Run init_db() twice to verify idempotency
    db.init_db()
    db.init_db()

    notebooks = client.get("/api/notebooks", headers=headers).json()
    assert len(notebooks) == 1
    assert notebooks[0]["title"] == "My first notebook"
    assert notebooks[0]["source_count"] == 1
    assert notebooks[0]["output_count"] == 1


def test_omitted_notebook_id_uses_latest_and_cross_notebook_sources_rejected(client: TestClient) -> None:
    headers = _signup(client, "nb_routing_user", "nb_routing@example.com")

    nb_old = client.post("/api/notebooks", headers=headers, json={"title": "Older NB"}).json()
    time.sleep(0.02)
    nb_new = client.post("/api/notebooks", headers=headers, json={"title": "Newer NB"}).json()

    # Upload source without notebook_id -> goes into nb_new (most recently updated)
    src_new = client.post(
        "/api/sources/text",
        headers=headers,
        json={"title": "Newer Source", "text": "Content for newer notebook."},
    ).json()
    assert src_new["notebook_id"] == nb_new["id"]

    # Add source explicitly to nb_old
    src_old = client.post(
        "/api/sources/text",
        headers=headers,
        json={"title": "Older Source", "text": "Content for older notebook.", "notebook_id": nb_old["id"]},
    ).json()
    assert src_old["notebook_id"] == nb_old["id"]

    # Cross-notebook source in chat / studio / suggestions -> 422
    r_chat = client.post(
        "/api/chat",
        headers=headers,
        json={"source_ids": [src_new["id"]], "question": "Hello?", "notebook_id": nb_old["id"]},
    )
    assert r_chat.status_code == 422
    assert "don't belong to this notebook" in r_chat.json()["detail"]

    r_studio = client.post(
        "/api/studio",
        headers=headers,
        json={"kind": "summary", "source_ids": [src_new["id"]], "notebook_id": nb_old["id"]},
    )
    assert r_studio.status_code == 422

    r_sug = client.post(
        "/api/suggestions",
        headers=headers,
        json={"source_ids": [src_new["id"]], "notebook_id": nb_old["id"]},
    )
    assert r_sug.status_code == 422


def test_chat_persists_messages_and_list_counts_and_clear(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    headers = _signup(client, "nb_chat_user", "nb_chat@example.com")
    nb = client.post("/api/notebooks", headers=headers, json={"title": "Chat NB"}).json()
    nb_id = nb["id"]

    src = client.post(
        "/api/sources/text",
        headers=headers,
        json={"title": "Biology", "text": "Mitochondria generate ATP.", "notebook_id": nb_id},
    ).json()

    monkeypatch.setattr(ai, "generate", lambda prompt, system=None: "Mitochondria produce ATP [1].")
    r_chat = client.post(
        "/api/chat",
        headers=headers,
        json={"source_ids": [src["id"]], "question": "What do mitochondria do?", "notebook_id": nb_id},
    )
    assert r_chat.status_code == 200

    msgs = client.get(f"/api/notebooks/{nb_id}/messages", headers=headers).json()
    assert len(msgs) == 2
    assert msgs[0]["role"] == "user"
    assert msgs[0]["content"] == "What do mitochondria do?"
    assert msgs[1]["role"] == "assistant"
    assert "ATP" in msgs[1]["content"]
    assert isinstance(msgs[1]["citations"], list)

    # Stats & list counts
    listed = client.get("/api/notebooks", headers=headers).json()
    nb_summary = next(n for n in listed if n["id"] == nb_id)
    assert nb_summary["source_count"] == 1
    assert nb_summary["message_count"] == 2
    assert nb_summary["output_count"] == 0

    stats = client.get("/api/me/stats", headers=headers).json()
    assert stats["notebooks"] >= 1

    # Clear messages
    r_clr = client.delete(f"/api/notebooks/{nb_id}/messages", headers=headers)
    assert r_clr.status_code == 200
    assert client.get(f"/api/notebooks/{nb_id}/messages", headers=headers).json() == []


def test_notebook_user_isolation(client: TestClient) -> None:
    headers_a = _signup(client, "nb_iso_a", "nb_iso_a@example.com")
    headers_b = _signup(client, "nb_iso_b", "nb_iso_b@example.com")

    nb_a = client.post("/api/notebooks", headers=headers_a, json={"title": "A Secret Notebook"}).json()
    nb_id = nb_a["id"]

    # User B cannot list, read, rename, delete, or access messages of User A's notebook
    b_list = client.get("/api/notebooks", headers=headers_b).json()
    assert all(n["id"] != nb_id for n in b_list)

    assert client.get(f"/api/notebooks/{nb_id}", headers=headers_b).status_code == 404
    assert client.patch(f"/api/notebooks/{nb_id}", headers=headers_b, json={"title": "Hacked"}).status_code == 404
    assert client.delete(f"/api/notebooks/{nb_id}", headers=headers_b).status_code == 404
    assert client.get(f"/api/notebooks/{nb_id}/messages", headers=headers_b).status_code == 404
    assert client.delete(f"/api/notebooks/{nb_id}/messages", headers=headers_b).status_code == 404
