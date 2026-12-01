from app import ai, store
from app.ingest import Chunk, chunk_units


def test_chunk_prose_size_overlap_and_no_loss() -> None:
    sentences = [f"Sentence number {i} contains unique token tok{i}." for i in range(1, 15)]
    units = [{"label": "Page 1", "text": " ".join(sentences)}]

    size = 140
    overlap = 40
    chunks = chunk_units(units, "pdf", size=size, overlap=overlap)

    assert len(chunks) > 1
    assert all(len(c.text) <= size for c in chunks)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    assert all(c.unit == 1 for c in chunks)

    # Every unique token must appear in at least one chunk (no text lost).
    combined = " ".join(c.text for c in chunks)
    for i in range(1, 15):
        assert f"tok{i}" in combined

    # Consecutive chunks should share overlapping content.
    for prev, nxt in zip(chunks, chunks[1:]):
        prev_words = set(prev.text.split())
        nxt_words = set(nxt.text.split())
        assert prev_words & nxt_words


def test_chunk_hard_splits_long_sentence_and_cleans_hyphens() -> None:
    long_word_seq = " ".join(f"word{i:03d}" for i in range(60))
    units = [
        {
            "label": "Page 1",
            "text": "Docu\u00adMind handles hy-\nphenated breaks cleanly. " + long_word_seq,
        }
    ]
    chunks = chunk_units(units, "pdf", size=100, overlap=20)
    assert len(chunks) > 2
    assert all(len(c.text) <= 100 for c in chunks)
    joined = " ".join(c.text for c in chunks)
    assert "DocuMind" in joined
    assert "hyphenated" in joined
    assert "word000" in joined
    assert "word059" in joined


def test_chunk_skips_short_units_preserving_unit_numbers() -> None:
    units = [
        {"label": "Page 1", "text": "First page has enough text to be chunked properly."},
        {"label": "Page 2", "text": "Too short"},  # < 20 chars -> skipped
        {"label": "Page 3", "text": "Third page must still report unit number three."},
    ]
    chunks = chunk_units(units, "pdf", size=200, overlap=20)
    assert [c.unit for c in chunks] == [1, 3]
    assert [c.index for c in chunks] == [0, 1]


def test_chunk_hindi_splits_on_danda() -> None:
    hindi = (
        "पहला वाक्य यहाँ समाप्त होता है। "
        "दूसरा वाक्य भी महत्वपूर्ण जानकारी रखता है। "
        "तीसरा वाक्य अध्ययन के लिए उपयोगी है। "
        "चौथा वाक्य अंतिम निष्कर्ष प्रस्तुत करता है।"
    )
    units = [{"label": "Section 1", "text": hindi}]
    chunks = chunk_units(units, "text", size=90, overlap=25)
    assert len(chunks) >= 2
    assert all(len(c.text) <= 90 for c in chunks)
    combined = " ".join(c.text for c in chunks)
    for phrase in ("पहला वाक्य", "दूसरा वाक्य", "तीसरा वाक्य", "चौथा वाक्य"):
        assert phrase in combined


def test_chunk_table_repeats_header() -> None:
    rows = [f"Row {r}: Item{r} | {r * 10}" for r in range(2, 22)]
    table_text = "\n".join(["Sheet: Sales", "Columns: Item | Amount", *rows])
    units = [{"label": "Sales · rows 2–21", "text": table_text}]

    chunks = chunk_units(units, "xlsx", size=140, overlap=20)
    assert len(chunks) > 1
    for c in chunks:
        lines = c.text.splitlines()
        assert lines[0] == "Sheet: Sales"
        assert lines[1] == "Columns: Item | Amount"
        assert len(lines) >= 3
    all_text = "\n".join(c.text for c in chunks)
    for r in range(2, 22):
        assert f"Row {r}: Item{r}" in all_text


def test_store_user_and_doc_isolation_and_delete(client) -> None:
    u1_doc1_chunks = [
        Chunk(unit=1, index=0, text="Quantum computing uses qubits and superposition."),
        Chunk(unit=2, index=1, text="Python FastAPI powers the DocuMind backend."),
    ]
    u1_doc2_chunks = [
        Chunk(unit=1, index=0, text="Photosynthesis converts sunlight into chemical energy."),
    ]
    u2_doc1_chunks = [
        Chunk(unit=1, index=0, text="Quantum computing secret belonging only to user two."),
    ]

    store.add_chunks(
        user_id="user-1",
        doc_id="doc-1",
        doc_name="physics.pdf",
        chunks=u1_doc1_chunks,
        labels=["Page 1", "Page 2"],
        vectors=ai.embed([c.text for c in u1_doc1_chunks]),
    )
    store.add_chunks(
        user_id="user-1",
        doc_id="doc-2",
        doc_name="biology.pdf",
        chunks=u1_doc2_chunks,
        labels=["Page 1"],
        vectors=ai.embed([c.text for c in u1_doc2_chunks]),
    )
    store.add_chunks(
        user_id="user-2",
        doc_id="doc-1",
        doc_name="secret.pdf",
        chunks=u2_doc1_chunks,
        labels=["Page 1"],
        vectors=ai.embed([c.text for c in u2_doc1_chunks]),
    )

    q_vec = ai.embed(["Quantum computing qubits"], query=True)[0]

    # Empty doc_ids -> []
    assert store.search("user-1", [], q_vec, k=5) == []

    # User 1 searching doc-1 only sees user-1's doc-1 chunks
    res_u1_d1 = store.search("user-1", ["doc-1"], q_vec, k=5)
    assert len(res_u1_d1) == 2
    assert all(r["metadata"]["user_id"] == "user-1" for r in res_u1_d1)
    assert all(r["metadata"]["doc_id"] == "doc-1" for r in res_u1_d1)
    assert {r["metadata"]["label"] for r in res_u1_d1} == {"Page 1", "Page 2"}
    assert "distance" in res_u1_d1[0]

    # User 1 searching both doc-1 and doc-2 sees 3 chunks total, never user-2's
    res_u1_both = store.search("user-1", ["doc-1", "doc-2"], q_vec, k=10)
    assert len(res_u1_both) == 3
    assert all(r["metadata"]["user_id"] == "user-1" for r in res_u1_both)
    assert {r["metadata"]["doc_id"] for r in res_u1_both} == {"doc-1", "doc-2"}

    # Deleting user-1's doc-1 does not affect user-2's doc-1
    store.delete_doc("user-1", "doc-1")
    assert store.search("user-1", ["doc-1"], q_vec, k=5) == []
    res_u2 = store.search("user-2", ["doc-1"], q_vec, k=5)
    assert len(res_u2) == 1
    assert res_u2[0]["metadata"]["user_id"] == "user-2"
