import pymupdf

from app import ai, db, store
from app.ingest import Chunk


def _upload_two_page_pdf(client, auth_headers) -> str:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Page one explains photosynthesis in green plants using chlorophyll.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Page two explains cellular respiration in mitochondria producing ATP.")
    pdf_bytes = doc.tobytes()
    doc.close()

    resp = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("biology.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 200
    return resp.json()["id"]


def test_chat_citations_history_and_short_followup(client, auth_headers, monkeypatch) -> None:
    sid = _upload_two_page_pdf(client, auth_headers)
    try:
        captured_embed_calls: list[tuple[list[str], bool]] = []
        captured_generate_calls: list[tuple[str, str | None]] = []

        orig_embed = ai.embed

        def spy_embed(texts, query=False):
            captured_embed_calls.append((list(texts), query))
            return orig_embed(texts, query=query)

        def fake_generate(prompt, system=None):
            captured_generate_calls.append((prompt, system))
            # Cite [1] explicitly; verify only [1] is returned.
            return "ATP is produced in mitochondria [1]."

        monkeypatch.setattr(ai, "embed", spy_embed)
        monkeypatch.setattr(ai, "generate", fake_generate)

        long_old_msg = "X" * 2000
        history = [
            {"role": "user", "content": "oldest user message should be dropped"},
            {"role": "assistant", "content": "oldest assistant message should be dropped"},
            {"role": "user", "content": "What is cellular respiration?"},
            {"role": "assistant", "content": long_old_msg},
            {"role": "user", "content": "Where does it happen?"},
            {"role": "assistant", "content": "In mitochondria."},
            {"role": "user", "content": "Tell me about mitochondria ATP"},
            {"role": "assistant", "content": "Mitochondria generate ATP."},
        ]

        # Short follow-up (< 6 words) should prepend previous user question for retrieval.
        r = client.post(
            "/api/chat",
            headers=auth_headers,
            json={
                "source_ids": [sid],
                "question": "And what about plants?",
                "history": history,
                "language": "en",
            },
        )
        assert r.status_code == 200
        data = r.json()
        assert data["answer"] == "ATP is produced in mitochondria [1]."
        assert len(data["citations"]) == 1
        assert data["citations"][0]["n"] == 1
        assert data["citations"][0]["source_id"] == sid
        assert data["citations"][0]["source_name"] == "biology.pdf"
        assert data["citations"][0]["label"] in ("Page 1", "Page 2")
        assert len(data["citations"][0]["text"]) <= 500

        # Short follow-up prepended previous user question in retrieval query
        assert captured_embed_calls[-1][1] is True
        retrieval_text = captured_embed_calls[-1][0][0]
        assert "Tell me about mitochondria ATP" in retrieval_text
        assert "And what about plants?" in retrieval_text

        # History in prompt: last 6 messages only, each truncated to 1500 chars
        prompt, _ = captured_generate_calls[-1]
        assert "oldest user message" not in prompt
        assert "What is cellular respiration?" in prompt
        assert "X" * 1500 in prompt
        assert "X" * 1501 not in prompt

        # Fallback to top 3 when answer contains no [n] citations
        monkeypatch.setattr(ai, "generate", lambda prompt, system=None: "Answer without explicit brackets.")
        r2 = client.post(
            "/api/chat",
            headers=auth_headers,
            json={"source_ids": [sid], "question": "Explain both photosynthesis and cellular respiration in detail."},
        )
        assert r2.status_code == 200
        assert len(r2.json()["citations"]) == 2  # only 2 chunks exist, <= 3
    finally:
        client.delete(f"/api/sources/{sid}", headers=auth_headers)


def test_chat_language_instructions(client, auth_headers, monkeypatch) -> None:
    sid = _upload_two_page_pdf(client, auth_headers)
    try:
        seen_systems: dict[str, str] = {}

        def capture_lang(lang):
            def _gen(prompt, system=None):
                seen_systems[lang] = system or ""
                return "Ok [1]."
            return _gen

        for lang, expected_snippet in [
            ("auto", "same language as the question"),
            ("en", "Reply in English"),
            ("hi", "simple Hindi in Devanagari"),
        ]:
            monkeypatch.setattr(ai, "generate", capture_lang(lang))
            r = client.post(
                "/api/chat",
                headers=auth_headers,
                json={"source_ids": [sid], "question": "Explain chlorophyll in plants", "language": lang},
            )
            assert r.status_code == 200
            assert expected_snippet in seen_systems[lang]
    finally:
        client.delete(f"/api/sources/{sid}", headers=auth_headers)


def test_chat_validation_and_user_isolation(client, auth_headers) -> None:
    # Empty source_ids -> 422
    r_empty = client.post("/api/chat", headers=auth_headers, json={"source_ids": [], "question": "Hello?"})
    assert r_empty.status_code == 422

    # Empty question -> 422
    r_blank_q = client.post("/api/chat", headers=auth_headers, json={"source_ids": ["any-id"], "question": "   "})
    assert r_blank_q.status_code == 422

    # Source belonging to another user -> 404
    other_src = db.add_source(
        user_id="other-user",
        name="secret.txt",
        kind="text",
        units=1,
        chunks=1,
        size_bytes=50,
    )
    store.add_chunks(
        user_id="other-user",
        doc_id=other_src["id"],
        doc_name="secret.txt",
        chunks=[Chunk(unit=1, index=0, text="Top secret data for other user only.")],
        labels=["Section 1"],
        vectors=ai.embed(["Top secret data for other user only."]),
    )
    try:
        r_other = client.post(
            "/api/chat",
            headers=auth_headers,
            json={"source_ids": [other_src["id"]], "question": "What is the secret?"},
        )
        assert r_other.status_code == 404
    finally:
        store.delete_doc("other-user", other_src["id"])
        db.delete_source("other-user", other_src["id"])
