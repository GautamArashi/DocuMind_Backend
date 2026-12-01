from datetime import datetime, timedelta, timezone

import jwt
import pymupdf

from app import ai, auth, db, store
from app.config import settings


def _signup(client, username: str, email: str, password: str = "secret1234", name: str = "User"):
    return client.post(
        "/api/auth/signup",
        json={"username": username, "email": email, "password": password, "name": name},
    )


def test_signup_login_email_and_username_and_public_user(client) -> None:
    r = _signup(client, "alice_1", "Alice@Example.com", "strongpass1", "Alice")
    assert r.status_code == 200
    data = r.json()
    assert data["token"]
    user = data["user"]
    assert user["username"] == "alice_1"
    assert user["email"] == "alice@example.com"
    assert user["has_password"] is True
    assert user["google_linked"] is False
    assert "password_hash" not in user

    # Login by username
    r_un = client.post("/api/auth/login", json={"identifier": "alice_1", "password": "strongpass1"})
    assert r_un.status_code == 200
    assert r_un.json()["user"]["id"] == user["id"]

    # Login by email (case-insensitive)
    r_em = client.post("/api/auth/login", json={"identifier": "ALICE@EXAMPLE.COM", "password": "strongpass1"})
    assert r_em.status_code == 200
    assert r_em.json()["user"]["id"] == user["id"]

    # Wrong password -> 401 generic
    r_bad_pw = client.post("/api/auth/login", json={"identifier": "alice_1", "password": "wrongpassword"})
    assert r_bad_pw.status_code == 401

    # Unknown user -> 401 same generic error
    r_unknown = client.post("/api/auth/login", json={"identifier": "nobody", "password": "wrongpassword"})
    assert r_unknown.status_code == 401
    assert r_unknown.json()["detail"] == r_bad_pw.json()["detail"]


def test_signup_validation_and_duplicates(client) -> None:
    assert _signup(client, "bob_1", "bob@example.com", "password123").status_code == 200

    # Duplicate username (case-insensitive) -> 409
    assert _signup(client, "BOB_1", "bob2@example.com", "password123").status_code == 409

    # Duplicate email (case-insensitive) -> 409
    assert _signup(client, "bob_2", "BOB@example.com", "password123").status_code == 409

    # Weak password (< 8 chars) -> 422
    assert _signup(client, "bob_3", "bob3@example.com", "short").status_code == 422

    # Bad username (too short or invalid chars) -> 422
    assert _signup(client, "ab", "ab@example.com", "password123").status_code == 422
    assert _signup(client, "bad user!", "bad@example.com", "password123").status_code == 422


def test_missing_invalid_expired_and_deleted_tokens(client) -> None:
    # Unauthenticated access to protected routes -> 401
    assert client.get("/api/sources").status_code == 401
    assert client.get("/api/me").status_code == 401
    assert client.post("/api/chat", json={"source_ids": ["x"], "question": "hi"}).status_code == 401

    # Invalid token -> 401
    assert client.get("/api/me", headers={"Authorization": "Bearer not.a.jwt"}).status_code == 401

    # Expired token -> 401
    expired = jwt.encode(
        {"sub": "some-id", "exp": datetime.now(timezone.utc) - timedelta(minutes=5)},
        settings.jwt_secret,
        algorithm="HS256",
    )
    assert client.get("/api/me", headers={"Authorization": f"Bearer {expired}"}).status_code == 401

    # Token for non-existent user -> 401
    ghost_token = auth.create_token("non-existent-user-id")
    assert client.get("/api/me", headers={"Authorization": f"Bearer {ghost_token}"}).status_code == 401


def test_google_disabled_and_google_login(client, monkeypatch) -> None:
    # Config returns null when google_client_id is empty
    monkeypatch.setattr(settings, "google_client_id", "")
    assert client.get("/api/auth/config").json() == {"google_client_id": None}

    # Google disabled -> 503
    r_503 = client.post("/api/auth/google", json={"credential": "fake-token"})
    assert r_503.status_code == 503

    # Google enabled with mocked token verification
    monkeypatch.setattr(settings, "google_client_id", "fake-client-id.apps.googleusercontent.com")
    assert client.get("/api/auth/config").json() == {
        "google_client_id": "fake-client-id.apps.googleusercontent.com"
    }

    monkeypatch.setattr(
        auth.google_id_token,
        "verify_oauth2_token",
        lambda token, req, aud: {
            "sub": "google-sub-123",
            "email": "guser@example.com",
            "email_verified": True,
            "name": "Google User",
            "picture": "https://example.com/pic.png",
        },
    )
    r_g = client.post("/api/auth/google", json={"credential": "valid-google-jwt"})
    assert r_g.status_code == 200
    g_data = r_g.json()
    assert g_data["user"]["email"] == "guser@example.com"
    assert g_data["user"]["has_password"] is False
    assert g_data["user"]["google_linked"] is True
    assert g_data["user"]["avatar_url"] == "https://example.com/pic.png"

    # Password login on Google-only account says it uses Google sign-in
    r_pw_login = client.post("/api/auth/login", json={"identifier": "guser@example.com", "password": "any"})
    assert r_pw_login.status_code == 401
    assert "Google" in r_pw_login.json()["detail"]

    # Google-only user can set an initial password without `current`
    g_headers = {"Authorization": f"Bearer {g_data['token']}"}
    r_set_pw = client.post("/api/me/password", headers=g_headers, json={"new": "newpass123"})
    assert r_set_pw.status_code == 200
    assert client.get("/api/me", headers=g_headers).json()["has_password"] is True


def test_profile_update_password_change_stats_and_delete_account(client) -> None:
    r1 = _signup(client, "charlie_1", "charlie@example.com", "oldpass123", "Charlie")
    assert r1.status_code == 200
    headers = {"Authorization": f"Bearer {r1.json()['token']}"}
    uid = r1.json()["user"]["id"]

    # Another user for username conflict test
    assert _signup(client, "taken_name", "taken@example.com", "pass12345").status_code == 200

    # Username conflict -> 409
    assert client.patch("/api/me", headers=headers, json={"username": "taken_name"}).status_code == 409

    # Valid profile update
    r_upd = client.patch("/api/me", headers=headers, json={"name": "Charles", "username": "charles_new"})
    assert r_upd.status_code == 200
    assert r_upd.json()["name"] == "Charles"
    assert r_upd.json()["username"] == "charles_new"

    # Wrong current password -> 401
    assert (
        client.post("/api/me/password", headers=headers, json={"current": "wrong", "new": "newpass123"}).status_code
        == 401
    )

    # Change password with correct current password
    assert (
        client.post("/api/me/password", headers=headers, json={"current": "oldpass123", "new": "newpass123"}).status_code
        == 200
    )
    assert client.post("/api/auth/login", json={"identifier": "charles_new", "password": "newpass123"}).status_code == 200

    # Add a source and a studio item, verify stats
    r_src = client.post(
        "/api/sources/text",
        headers=headers,
        json={"title": "My Note", "text": "Content for stats and deletion verification test."},
    )
    assert r_src.status_code == 200
    src_id = r_src.json()["id"]
    db.add_studio_item(uid, "quiz", "Quiz 1", ["My Note"], {"questions": []})

    r_stats = client.get("/api/me/stats", headers=headers)
    assert r_stats.status_code == 200
    assert r_stats.json() == {"sources": 1, "quizzes": 1, "studio_items": 1}

    # Delete account -> sources, vectors, files, studio items, and user are gone
    q_vec = ai.embed(["deletion verification"], query=True)[0]
    assert len(store.search(uid, [src_id], q_vec, k=5)) > 0

    assert client.delete("/api/me", headers=headers).status_code == 200
    assert store.search(uid, [src_id], q_vec, k=5) == []
    assert not (settings.data_dir / "sources" / f"{src_id}.json").exists()
    assert db.get_user_by_id(uid) is None
    assert client.get("/api/me", headers=headers).status_code == 401


def test_cross_user_isolation(client) -> None:
    r_a = _signup(client, "user_alpha", "alpha@example.com", "pass12345")
    r_b = _signup(client, "user_beta", "beta@example.com", "pass12345")
    assert r_a.status_code == 200 and r_b.status_code == 200

    headers_a = {"Authorization": f"Bearer {r_a.json()['token']}"}
    headers_b = {"Authorization": f"Bearer {r_b.json()['token']}"}

    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Confidential content owned exclusively by User Alpha.")
    pdf_bytes = doc.tobytes()
    doc.close()

    r_up = client.post(
        "/api/sources/upload",
        headers=headers_a,
        files={"file": ("alpha_secret.pdf", pdf_bytes, "application/pdf")},
    )
    assert r_up.status_code == 200
    sid = r_up.json()["id"]

    try:
        # User B cannot list User A's source
        b_list = client.get("/api/sources", headers=headers_b).json()
        assert all(s["id"] != sid for s in b_list)

        # User B cannot chat with, download, read units, read outline, or delete User A's source
        assert (
            client.post(
                "/api/chat",
                headers=headers_b,
                json={"source_ids": [sid], "question": "What is inside?"},
            ).status_code
            == 404
        )
        assert client.get(f"/api/sources/{sid}/file", headers=headers_b).status_code == 404
        assert client.get(f"/api/sources/{sid}/units/1", headers=headers_b).status_code == 404
        assert client.get(f"/api/sources/{sid}/outline", headers=headers_b).status_code == 404
        assert client.delete(f"/api/sources/{sid}", headers=headers_b).status_code == 404

        # User A still has full access
        assert client.get(f"/api/sources/{sid}/units/1", headers=headers_a).status_code == 200
    finally:
        client.delete(f"/api/sources/{sid}", headers=headers_a)
