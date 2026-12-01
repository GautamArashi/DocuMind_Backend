import pymupdf

from app import ai


def _upload_sample_pdf(client, headers, text_by_page: list[str], name: str = "study.pdf") -> str:
    doc = pymupdf.open()
    for page_text in text_by_page:
        page = doc.new_page()
        page.insert_text((72, 72), page_text)
    pdf_bytes = doc.tobytes()
    doc.close()

    r = client.post(
        "/api/sources/upload",
        headers=headers,
        files={"file": (name, pdf_bytes, "application/pdf")},
    )
    assert r.status_code == 200
    return r.json()["id"]


def test_quiz_valid_saved_invalid_dropped_and_all_invalid_502(client, auth_headers, monkeypatch) -> None:
    sid = _upload_sample_pdf(
        client,
        auth_headers,
        [
            "Page one covers Newton's first law of motion and inertia.",
            "Page two covers Newton's second law F = ma.",
        ],
    )
    try:
        # Mix of valid and invalid questions -> invalid ones are dropped
        monkeypatch.setattr(
            ai,
            "generate_json",
            lambda prompt, system=None: {
                "title": "Physics Quiz",
                "questions": [
                    {
                        "question": "What does Newton's second law state?",
                        "options": ["F = ma", "E = mc^2", "V = IR", "PV = nRT"],
                        "answer_index": 0,
                        "explanation": "Force equals mass times acceleration.",
                        "source": "Page 2",
                    },
                    {
                        "question": "",  # invalid: empty question
                        "options": ["A", "B"],
                        "answer_index": 0,
                    },
                    {
                        "question": "Too few options?",
                        "options": ["Only one"],  # invalid: < 2 options
                        "answer_index": 0,
                    },
                    {
                        "question": "Out of range index?",
                        "options": ["A", "B", "C", "D"],
                        "answer_index": 5,  # invalid: out of range
                    },
                    {
                        "question": "Boolean index?",
                        "options": ["True", "False"],
                        "answer_index": True,  # invalid: bool
                    },
                ],
            },
        )

        r = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "quiz", "source_ids": [sid], "count": 5, "difficulty": "medium"},
        )
        assert r.status_code == 200
        item = r.json()
        assert item["kind"] == "quiz"
        assert item["title"] == "Physics Quiz"
        assert item["source_names"] == ["study.pdf"]
        assert len(item["payload"]["questions"]) == 1
        assert item["payload"]["questions"][0]["source"] == "Page 2"

        # Listed in GET /api/studio
        r_list = client.get("/api/studio", headers=auth_headers)
        assert r_list.status_code == 200
        assert any(i["id"] == item["id"] for i in r_list.json())

        # All-invalid questions -> 502
        monkeypatch.setattr(
            ai,
            "generate_json",
            lambda prompt, system=None: {
                "title": "Bad Quiz",
                "questions": [{"question": "No options", "options": ["One"], "answer_index": 0}],
            },
        )
        r_502 = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "quiz", "source_ids": [sid]},
        )
        assert r_502.status_code == 502
        assert "Couldn't generate a valid quiz" in r_502.json()["detail"]

        # Delete item
        assert client.delete(f"/api/studio/{item['id']}", headers=auth_headers).status_code == 200
        assert client.delete(f"/api/studio/{item['id']}", headers=auth_headers).status_code == 404
    finally:
        client.delete(f"/api/sources/{sid}", headers=auth_headers)


def test_quiz_count_clamping_topic_retrieval_and_languages(client, auth_headers, monkeypatch) -> None:
    sid = _upload_sample_pdf(
        client,
        auth_headers,
        ["Photosynthesis converts light energy into chemical energy in chloroplasts."],
        name="bio.pdf",
    )
    try:
        prompts: list[str] = []
        embed_calls: list[tuple[list[str], bool]] = []
        orig_embed = ai.embed

        def spy_embed(texts, query=False):
            embed_calls.append((list(texts), query))
            return orig_embed(texts, query=query)

        def fake_json(prompt, system=None):
            prompts.append(prompt)
            return {
                "title": "Bio Quiz",
                "questions": [
                    {
                        "question": "Where does photosynthesis occur?",
                        "options": ["Chloroplasts", "Nucleus", "Ribosome", "Golgi"],
                        "answer_index": 0,
                        "explanation": "It occurs in chloroplasts.",
                        "source": "Page 1",
                    }
                ],
            }

        monkeypatch.setattr(ai, "embed", spy_embed)
        monkeypatch.setattr(ai, "generate_json", fake_json)

        # Count clamped: 1 -> 3, 50 -> 20
        client.post("/api/studio", headers=auth_headers, json={"kind": "quiz", "source_ids": [sid], "count": 1})
        assert "Create exactly 3 multiple-choice questions" in prompts[-1]

        client.post("/api/studio", headers=auth_headers, json={"kind": "quiz", "source_ids": [sid], "count": 50})
        assert "Create exactly 20 multiple-choice questions" in prompts[-1]

        # Topic path uses retrieval (ai.embed with query=True)
        embed_calls.clear()
        r_topic = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "quiz", "source_ids": [sid], "topic": "chloroplasts"},
        )
        assert r_topic.status_code == 200
        assert embed_calls == [(["chloroplasts"], True)]
        assert "Focus topic: chloroplasts" in prompts[-1]

        # Language instructions
        for lang, expected in [
            ("auto", "main language of the source material"),
            ("en", "Write in English"),
            ("hi", "simple Hindi in Devanagari"),
        ]:
            client.post(
                "/api/studio",
                headers=auth_headers,
                json={"kind": "quiz", "source_ids": [sid], "language": lang},
            )
            assert expected in prompts[-1]

        # Unknown kind -> 422
        r_other_kind = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "flashcards", "source_ids": [sid]},
        )
        assert r_other_kind.status_code == 422
    finally:
        # Clean up all studio items created by this user & source
        for item in client.get("/api/studio", headers=auth_headers).json():
            client.delete(f"/api/studio/{item['id']}", headers=auth_headers)
        client.delete(f"/api/sources/{sid}", headers=auth_headers)


def test_studio_user_isolation(client, monkeypatch) -> None:
    r_a = client.post(
        "/api/auth/signup",
        json={"username": "studio_a", "email": "studio_a@example.com", "password": "password123"},
    )
    r_b = client.post(
        "/api/auth/signup",
        json={"username": "studio_b", "email": "studio_b@example.com", "password": "password123"},
    )
    headers_a = {"Authorization": f"Bearer {r_a.json()['token']}"}
    headers_b = {"Authorization": f"Bearer {r_b.json()['token']}"}

    sid_a = _upload_sample_pdf(
        client,
        headers_a,
        ["User A private study material on thermodynamics."],
        name="thermo.pdf",
    )
    monkeypatch.setattr(
        ai,
        "generate_json",
        lambda prompt, system=None: {
            "title": "Thermo Quiz",
            "questions": [
                {
                    "question": "Topic?",
                    "options": ["Thermodynamics", "Optics", "Acoustics", "Statics"],
                    "answer_index": 0,
                    "explanation": "From text.",
                    "source": "Page 1",
                }
            ],
        },
    )

    try:
        # User A creates quiz
        r_q = client.post("/api/studio", headers=headers_a, json={"kind": "quiz", "source_ids": [sid_a]})
        assert r_q.status_code == 200
        item_id = r_q.json()["id"]

        # User B cannot generate quiz from User A's source -> 404
        assert (
            client.post("/api/studio", headers=headers_b, json={"kind": "quiz", "source_ids": [sid_a]}).status_code
            == 404
        )

        # User B cannot see or delete User A's studio item
        assert all(i["id"] != item_id for i in client.get("/api/studio", headers=headers_b).json())
        assert client.delete(f"/api/studio/{item_id}", headers=headers_b).status_code == 404
    finally:
        for item in client.get("/api/studio", headers=headers_a).json():
            client.delete(f"/api/studio/{item['id']}", headers=headers_a)
        client.delete(f"/api/sources/{sid_a}", headers=headers_a)


def test_studio_summary_keypoints_notes_and_languages(client, auth_headers, monkeypatch) -> None:
    sid1 = _upload_sample_pdf(
        client,
        auth_headers,
        [
            "Unit one unique alpha content about thermodynamics.",
            "Unit two unique beta content about entropy and enthalpy.",
            "Unit three unique gamma content about Carnot cycles.",
        ],
        name="physics.pdf",
    )
    sid2 = _upload_sample_pdf(
        client,
        auth_headers,
        ["Chemistry unit one discusses molecular orbital theory."],
        name="chem.pdf",
    )

    try:
        prompts: list[str] = []

        def fake_generate(prompt, system=None):
            prompts.append(prompt)
            return "- Generated markdown output"

        monkeypatch.setattr(ai, "generate", fake_generate)

        # Full summary (1 source)
        r_sum = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "summary", "source_ids": [sid1], "language": "en"},
        )
        assert r_sum.status_code == 200
        assert r_sum.json()["title"] == "Summary: physics.pdf"
        assert r_sum.json()["payload"]["markdown"] == "- Generated markdown output"
        assert "Write in English" in prompts[-1]

        # Chapter mode: only units 2..2 should be sent
        r_chap = client.post(
            "/api/studio",
            headers=auth_headers,
            json={
                "kind": "summary",
                "source_ids": [sid1],
                "language": "hi",
                "chapter": {"title": "Entropy", "start": 2, "end": 2},
            },
        )
        assert r_chap.status_code == 200
        assert r_chap.json()["title"] == "Summary: physics.pdf (Entropy)"
        assert "Unit two unique beta" in prompts[-1]
        assert "Unit one unique alpha" not in prompts[-1]
        assert "Unit three unique gamma" not in prompts[-1]
        assert "simple Hindi in Devanagari" in prompts[-1]

        # Keypoints and notes
        r_kp = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "keypoints", "source_ids": [sid1], "language": "auto"},
        )
        assert r_kp.status_code == 200
        assert r_kp.json()["title"] == "Key points: physics.pdf"
        assert "main language of the source material" in prompts[-1]

        r_notes = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "notes", "source_ids": [sid1]},
        )
        assert r_notes.status_code == 200
        assert r_notes.json()["title"] == "Study notes: physics.pdf"

        # Multiple sources -> "## <name>" sections and "+1" in title
        r_multi = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "summary", "source_ids": [sid1, sid2]},
        )
        assert r_multi.status_code == 200
        assert r_multi.json()["title"] == "Summary: physics.pdf +1"
        md = r_multi.json()["payload"]["markdown"]
        assert "## physics.pdf" in md
        assert "## chem.pdf" in md
    finally:
        for item in client.get("/api/studio", headers=auth_headers).json():
            client.delete(f"/api/studio/{item['id']}", headers=auth_headers)
        client.delete(f"/api/sources/{sid1}", headers=auth_headers)
        client.delete(f"/api/sources/{sid2}", headers=auth_headers)


def test_studio_long_source_triggers_map_reduce(client, auth_headers, monkeypatch) -> None:
    # Create a text source > 12,000 chars across multiple sections
    big_para = " ".join(f"word{i}" for i in range(400))  # ~2600 chars
    long_text = "\n\n".join(big_para for _ in range(7))  # ~18,200 chars -> 2+ blocks
    r_src = client.post(
        "/api/sources/text",
        headers=auth_headers,
        json={"title": "Long Book", "text": long_text},
    )
    assert r_src.status_code == 200
    sid = r_src.json()["id"]

    try:
        calls: list[str] = []

        def fake_generate(prompt, system=None):
            calls.append(prompt)
            return "Partial or final summary"

        monkeypatch.setattr(ai, "generate", fake_generate)

        r = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "summary", "source_ids": [sid]},
        )
        assert r.status_code == 200
        # At least 2 map calls + 1 reduce call = >= 3 calls
        assert len(calls) >= 3
        assert "Combine these partial summaries" in calls[-1]
    finally:
        for item in client.get("/api/studio", headers=auth_headers).json():
            client.delete(f"/api/studio/{item['id']}", headers=auth_headers)
        client.delete(f"/api/sources/{sid}", headers=auth_headers)


def test_studio_compare_and_isolation(client, auth_headers, monkeypatch) -> None:
    from app import store

    sid_a = _upload_sample_pdf(client, auth_headers, ["Source A discusses neural networks."], name="a.pdf")
    sid_b = _upload_sample_pdf(client, auth_headers, ["Source B discusses decision trees."], name="b.pdf")

    # Another user's source
    r_other = client.post(
        "/api/auth/signup",
        json={"username": "other_cmp", "email": "other_cmp@example.com", "password": "password123"},
    )
    other_headers = {"Authorization": f"Bearer {r_other.json()['token']}"}
    sid_other = _upload_sample_pdf(client, other_headers, ["Private other user source."], name="priv.pdf")

    try:
        # Compare with 1 source -> 422
        assert (
            client.post("/api/studio", headers=auth_headers, json={"kind": "compare", "source_ids": [sid_a]}).status_code
            == 422
        )

        # Compare with another user's source -> 404
        assert (
            client.post(
                "/api/studio",
                headers=auth_headers,
                json={"kind": "compare", "source_ids": [sid_a, sid_other]},
            ).status_code
            == 404
        )
        assert (
            client.post(
                "/api/studio",
                headers=auth_headers,
                json={"kind": "summary", "source_ids": [sid_other]},
            ).status_code
            == 404
        )

        # Compare retrieves from every source separately
        searched_docs: list[list[str]] = []
        orig_search = store.search

        def spy_search(user_id, doc_ids, vector, k):
            searched_docs.append(list(doc_ids))
            return orig_search(user_id, doc_ids, vector, k)

        monkeypatch.setattr(store, "search", spy_search)
        monkeypatch.setattr(ai, "generate", lambda prompt, system=None: "## Overview of each source\n...")

        r_cmp = client.post(
            "/api/studio",
            headers=auth_headers,
            json={"kind": "compare", "source_ids": [sid_a, sid_b], "topic": "models", "language": "en"},
        )
        assert r_cmp.status_code == 200
        assert r_cmp.json()["title"] == "Comparison: a.pdf vs b.pdf"
        assert searched_docs == [[sid_a], [sid_b]]
    finally:
        for item in client.get("/api/studio", headers=auth_headers).json():
            client.delete(f"/api/studio/{item['id']}", headers=auth_headers)
        client.delete(f"/api/sources/{sid_a}", headers=auth_headers)
        client.delete(f"/api/sources/{sid_b}", headers=auth_headers)
        client.delete(f"/api/sources/{sid_other}", headers=other_headers)
