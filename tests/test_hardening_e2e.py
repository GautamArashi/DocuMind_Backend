import io

from docx import Document
from fastapi import HTTPException
from fastapi.testclient import TestClient
import pymupdf

from app import ai, auth, db, store
from app.config import settings
from app.main import app


def _make_pdf() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Neural networks learn representations through backpropagation.")
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx() -> bytes:
    doc = Document()
    doc.add_heading("Transformers", level=1)
    doc.add_paragraph("Self-attention allows parallel sequence modeling across tokens.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def test_login_and_signup_rate_limits(client, monkeypatch) -> None:
    clock = [1000.0]
    monkeypatch.setattr(auth, "_now", lambda: clock[0])

    # Sign up user
    r = client.post(
        "/api/auth/signup",
        json={"username": "rl_user", "email": "rl@example.com", "password": "password123"},
    )
    assert r.status_code == 200

    # 5 failed logins (mixed case) -> 6th returns 429
    for i in range(5):
        ident = "RL_USER" if i % 2 == 0 else "rl_user"
        resp = client.post("/api/auth/login", json={"identifier": ident, "password": "wrongpassword"})
        assert resp.status_code == 401

    r_429 = client.post("/api/auth/login", json={"identifier": "rl_user", "password": "password123"})
    assert r_429.status_code == 429
    assert "Too many attempts" in r_429.json()["detail"]

    # Advance clock past 10 minutes -> login succeeds and clears failure counter
    clock[0] += 601.0
    assert client.post("/api/auth/login", json={"identifier": "rl_user", "password": "password123"}).status_code == 200

    # 1 more failure after success should NOT trigger 429 (counter was cleared)
    assert client.post("/api/auth/login", json={"identifier": "rl_user", "password": "wrong"}).status_code == 401

    # Signup limit: 1 already used in this window, 9 more allowed, 11th returns 429
    for idx in range(9):
        resp = client.post(
            "/api/auth/signup",
            json={
                "username": f"rl_extra_{idx}",
                "email": f"rl_extra_{idx}@example.com",
                "password": "password123",
            },
        )
        assert resp.status_code == 200

    r_signup_429 = client.post(
        "/api/auth/signup",
        json={"username": "rl_extra_10", "email": "rl_extra_10@example.com", "password": "password123"},
    )
    assert r_signup_429.status_code == 429

    # Advance clock past 1 hour -> signup works again
    clock[0] += 3601.0
    assert (
        client.post(
            "/api/auth/signup",
            json={"username": "rl_after_hr", "email": "rl_after_hr@example.com", "password": "password123"},
        ).status_code
        == 200
    )


def test_global_500_error_handler_does_not_leak_internals(auth_headers, monkeypatch) -> None:
    monkeypatch.setattr(db, "list_sources", lambda _uid: (_ for _ in ()).throw(RuntimeError("secret_db_crash")))
    with TestClient(app, raise_server_exceptions=False) as err_client:
        r = err_client.get("/api/sources", headers=auth_headers)
    assert r.status_code == 500
    assert r.json() == {"detail": "Something went wrong on our side. Please try again."}


def test_suggestions_and_studio_get_item(client, auth_headers, monkeypatch) -> None:
    r_up = client.post(
        "/api/sources/text",
        headers=auth_headers,
        json={"title": "ML Note", "text": "Gradient descent minimizes loss functions iteratively."},
    )
    assert r_up.status_code == 200
    sid = r_up.json()["id"]

    try:
        # Valid suggestions
        monkeypatch.setattr(
            ai,
            "generate_json",
            lambda prompt, system=None: {
                "questions": [
                    "What does gradient descent minimize?",
                    "How does gradient descent update parameters?",
                    "Why is learning rate important?",
                    "Extra fourth question should be trimmed",
                ]
            },
        )
        r_sug = client.post("/api/suggestions", headers=auth_headers, json={"source_ids": [sid], "language": "en"})
        assert r_sug.status_code == 200
        assert len(r_sug.json()["questions"]) == 3

        # Malformed JSON (502 from ai.generate_json) -> empty list instead of failing
        def raise_502(*_args, **_kwargs):
            raise HTTPException(status_code=502, detail="Gemini returned invalid JSON")

        monkeypatch.setattr(ai, "generate_json", raise_502)
        r_mal = client.post("/api/suggestions", headers=auth_headers, json={"source_ids": [sid]})
        assert r_mal.status_code == 200
        assert r_mal.json() == {"questions": []}
    finally:
        client.delete(f"/api/sources/{sid}", headers=auth_headers)


def test_input_limits(client, auth_headers) -> None:
    # Password > 128 chars -> 422
    r_pw = client.post(
        "/api/auth/signup",
        json={"username": "longpw_u", "email": "longpw@example.com", "password": "a" * 129},
    )
    assert r_pw.status_code == 422

    # Pasted text > 2,000,000 chars -> 422
    r_txt = client.post(
        "/api/sources/text",
        headers=auth_headers,
        json={"title": "Too Big", "text": "x" * 2_000_001},
    )
    assert r_txt.status_code == 422

    # source_ids > 10 -> 422
    eleven_ids = [f"id-{i}" for i in range(11)]
    assert client.post("/api/chat", headers=auth_headers, json={"source_ids": eleven_ids, "question": "hi"}).status_code == 422
    assert client.post("/api/suggestions", headers=auth_headers, json={"source_ids": eleven_ids}).status_code == 422
    assert client.post("/api/studio", headers=auth_headers, json={"kind": "summary", "source_ids": eleven_ids}).status_code == 422

    # question > 2,000 chars -> 422
    assert (
        client.post(
            "/api/chat",
            headers=auth_headers,
            json={"source_ids": ["s1"], "question": "q" * 2001},
        ).status_code
        == 422
    )


def test_end_to_end_user_lifecycle(client, monkeypatch) -> None:
    # 1. Sign up
    r_su = client.post(
        "/api/auth/signup",
        json={"username": "e2e_student", "email": "e2e@example.com", "password": "password123", "name": "E2E"},
    )
    assert r_su.status_code == 200
    token = r_su.json()["token"]
    uid = r_su.json()["user"]["id"]
    headers = {"Authorization": f"Bearer {token}"}

    # 2. Upload PDF and DOCX
    r_pdf = client.post(
        "/api/sources/upload",
        headers=headers,
        files={"file": ("nn.pdf", _make_pdf(), "application/pdf")},
    )
    r_docx = client.post(
        "/api/sources/upload",
        headers=headers,
        files={"file": ("attn.docx", _make_docx(), "application/octet-stream")},
    )
    assert r_pdf.status_code == 200 and r_docx.status_code == 200
    pdf_id = r_pdf.json()["id"]
    docx_id = r_docx.json()["id"]

    # 3. Chat with citations
    monkeypatch.setattr(ai, "generate", lambda prompt, system=None: "Backpropagation trains neural networks [1].")
    r_chat = client.post(
        "/api/chat",
        headers=headers,
        json={"source_ids": [pdf_id, docx_id], "question": "How do neural networks learn?", "language": "en"},
    )
    assert r_chat.status_code == 200
    assert len(r_chat.json()["citations"]) == 1

    # 4. Generate quiz, summary, keypoints, notes, compare
    monkeypatch.setattr(
        ai,
        "generate_json",
        lambda prompt, system=None: {
            "title": "DL Quiz",
            "questions": [
                {
                    "question": "What trains neural networks?",
                    "options": ["Backpropagation", "Sorting", "Hashing", "Caching"],
                    "answer_index": 0,
                    "explanation": "Backpropagation computes gradients.",
                    "source": "Page 1",
                }
            ],
        },
    )
    r_quiz = client.post("/api/studio", headers=headers, json={"kind": "quiz", "source_ids": [pdf_id]})
    assert r_quiz.status_code == 200
    quiz_id = r_quiz.json()["id"]

    for kind, sids in [
        ("summary", [pdf_id]),
        ("keypoints", [pdf_id]),
        ("notes", [docx_id]),
        ("compare", [pdf_id, docx_id]),
    ]:
        r_st = client.post("/api/studio", headers=headers, json={"kind": kind, "source_ids": sids})
        assert r_st.status_code == 200

    # 5. List studio items & get single studio item
    r_list = client.get("/api/studio", headers=headers)
    assert r_list.status_code == 200
    assert len(r_list.json()) == 5

    r_one = client.get(f"/api/studio/{quiz_id}", headers=headers)
    assert r_one.status_code == 200
    assert r_one.json()["id"] == quiz_id

    # 6. Get suggestions
    monkeypatch.setattr(ai, "generate_json", lambda prompt, system=None: {"questions": ["Q1?", "Q2?", "Q3?"]})
    r_sug = client.post("/api/suggestions", headers=headers, json={"source_ids": [pdf_id, docx_id]})
    assert r_sug.status_code == 200
    assert r_sug.json()["questions"] == ["Q1?", "Q2?", "Q3?"]

    # 7. Delete one source
    assert client.delete(f"/api/sources/{pdf_id}", headers=headers).status_code == 200
    assert not (settings.data_dir / "files" / f"{pdf_id}.pdf").exists()

    # 8. Delete account -> everything cleaned up
    assert client.delete("/api/me", headers=headers).status_code == 200
    assert db.get_user_by_id(uid) is None
    assert db.list_sources(uid) == []
    assert db.list_studio_items(uid) == []
    q_vec = ai.embed(["neural networks"], query=True)[0]
    assert store.search(uid, [pdf_id, docx_id], q_vec, k=5) == []
    assert not (settings.data_dir / "sources" / f"{docx_id}.json").exists()
    assert client.get("/api/me", headers=headers).status_code == 401
