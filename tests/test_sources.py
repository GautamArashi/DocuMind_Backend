import io

import openpyxl
import pymupdf
from docx import Document
from pptx import Presentation
from pptx.util import Inches

from app import ai, store
from app.config import settings


def _make_pdf_bytes() -> bytes:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "Chapter One: Quantum mechanics introduces wave-particle duality.")
    p2 = doc.new_page()
    p2.insert_text((72, 72), "Chapter Two: Linear algebra is essential for state vectors.")
    doc.set_toc([[1, "Chapter 1", 1], [1, "Chapter 2", 2]])
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes() -> bytes:
    doc = Document()
    doc.add_heading("Project Overview", level=1)
    doc.add_paragraph("DocuMind AI indexes Word documents with headings and paragraphs.")
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_xlsx_bytes() -> bytes:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Metrics"
    ws.append(["Name", "Score"])
    ws.append(["Precision", "0.95"])
    ws.append(["Recall", "0.92"])
    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    return buf.getvalue()


def _make_pptx_bytes() -> bytes:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])
    tb = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    tb.text_frame.text = "Presentation slide summarizing DocuMind AI architecture."
    buf = io.BytesIO()
    prs.save(buf)
    return buf.getvalue()


def test_upload_all_types_list_units_outline_file_and_delete(client, auth_headers) -> None:
    user_id = client.get("/api/me", headers=auth_headers).json()["id"]

    # 1. Upload PDF, DOCX, XLSX, PPTX
    r_pdf = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("../nested/lecture.pdf", _make_pdf_bytes(), "application/pdf")},
    )
    assert r_pdf.status_code == 200
    pdf_src = r_pdf.json()
    assert pdf_src["name"] == "lecture.pdf"  # filename sanitized
    assert pdf_src["kind"] == "pdf"
    assert pdf_src["units"] == 2
    assert pdf_src["chunks"] >= 2

    r_docx = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("notes.docx", _make_docx_bytes(), "application/octet-stream")},
    )
    assert r_docx.status_code == 200
    docx_src = r_docx.json()

    r_xlsx = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("metrics.xlsx", _make_xlsx_bytes(), "application/octet-stream")},
    )
    assert r_xlsx.status_code == 200
    xlsx_src = r_xlsx.json()

    r_pptx = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("deck.pptx", _make_pptx_bytes(), "application/octet-stream")},
    )
    assert r_pptx.status_code == 200
    pptx_src = r_pptx.json()

    # 2. Pasted text source (with empty title -> first 40 chars)
    pasted = "This is a pasted text note about machine learning and retrieval."
    r_text = client.post("/api/sources/text", headers=auth_headers, json={"title": "", "text": pasted})
    assert r_text.status_code == 200
    text_src = r_text.json()
    assert text_src["name"] == pasted[:40]
    assert text_src["kind"] == "text"

    # 3. List sources (newest first)
    r_list = client.get("/api/sources", headers=auth_headers)
    assert r_list.status_code == 200
    listed_ids = [s["id"] for s in r_list.json()]
    assert text_src["id"] in listed_ids
    assert pdf_src["id"] in listed_ids
    assert listed_ids.index(text_src["id"]) < listed_ids.index(pdf_src["id"])

    # 4. Units endpoint
    r_unit = client.get(f"/api/sources/{pdf_src['id']}/units/2", headers=auth_headers)
    assert r_unit.status_code == 200
    assert r_unit.json()["n"] == 2
    assert r_unit.json()["total"] == 2
    assert r_unit.json()["label"] == "Page 2"
    assert "Linear algebra" in r_unit.json()["text"]
    assert client.get(f"/api/sources/{pdf_src['id']}/units/0", headers=auth_headers).status_code == 404
    assert client.get(f"/api/sources/{pdf_src['id']}/units/3", headers=auth_headers).status_code == 404

    # 5. File endpoint (PDF exists, DOCX has no stored file)
    r_file = client.get(f"/api/sources/{pdf_src['id']}/file", headers=auth_headers)
    assert r_file.status_code == 200
    assert r_file.headers["content-type"] == "application/pdf"
    assert client.get(f"/api/sources/{docx_src['id']}/file", headers=auth_headers).status_code == 404

    # 6. Outline endpoint (PDF uses bookmarks, non-PDF uses 10-unit blocks)
    r_pdf_outline = client.get(f"/api/sources/{pdf_src['id']}/outline", headers=auth_headers)
    assert r_pdf_outline.status_code == 200
    assert r_pdf_outline.json() == [
        {"title": "Chapter 1", "start": 1, "end": 1, "level": 1},
        {"title": "Chapter 2", "start": 2, "end": 2, "level": 1},
    ]

    r_docx_outline = client.get(f"/api/sources/{docx_src['id']}/outline", headers=auth_headers)
    assert r_docx_outline.status_code == 200
    assert r_docx_outline.json()[0]["start"] == 1
    assert r_docx_outline.json()[0]["end"] == 1

    # 7. Delete PDF source -> vectors, files, and DB row are all gone
    q_vec = ai.embed(["Quantum mechanics"], query=True)[0]
    assert len(store.search(user_id, [pdf_src["id"]], q_vec, k=5)) > 0

    r_del = client.delete(f"/api/sources/{pdf_src['id']}", headers=auth_headers)
    assert r_del.status_code == 200
    assert store.search(user_id, [pdf_src["id"]], q_vec, k=5) == []
    assert not (settings.data_dir / "sources" / f"{pdf_src['id']}.json").exists()
    assert not (settings.data_dir / "files" / f"{pdf_src['id']}.pdf").exists()
    assert client.delete(f"/api/sources/{pdf_src['id']}", headers=auth_headers).status_code == 404

    # Clean up remaining sources
    for sid in (docx_src["id"], xlsx_src["id"], pptx_src["id"], text_src["id"]):
        assert client.delete(f"/api/sources/{sid}", headers=auth_headers).status_code == 200


def test_upload_size_limit_413(client, auth_headers, monkeypatch) -> None:
    monkeypatch.setattr(settings, "max_upload_mb", 0)
    r = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("small.txt", b"Some valid text content over 20 chars.", "text/plain")},
    )
    assert r.status_code == 413
    # Ensure no leftover temp files in data_dir/files
    leftovers = list((settings.data_dir / "files").glob("tmp_*"))
    assert leftovers == []


def test_upload_and_text_error_cases(client, auth_headers) -> None:
    # Old .doc -> 415
    r_doc = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("legacy.doc", b"dummy", "application/msword")},
    )
    assert r_doc.status_code == 415

    # Blank PDF -> 422
    blank = pymupdf.open()
    blank.new_page()
    blank_bytes = blank.tobytes()
    blank.close()
    r_blank = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("blank.pdf", blank_bytes, "application/pdf")},
    )
    assert r_blank.status_code == 422

    # Corrupt DOCX -> 422
    r_bad_docx = client.post(
        "/api/sources/upload",
        headers=auth_headers,
        files={"file": ("bad.docx", b"not a docx", "application/octet-stream")},
    )
    assert r_bad_docx.status_code == 422

    # Pasted text too short -> 422
    r_short = client.post("/api/sources/text", headers=auth_headers, json={"title": "Short", "text": "Too short"})
    assert r_short.status_code == 422
