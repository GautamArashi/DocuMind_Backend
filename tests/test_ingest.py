import io
from pathlib import Path

import pymupdf
import openpyxl
import pytest
from docx import Document
from fastapi import HTTPException
from pptx import Presentation
from pptx.util import Inches

from app.ingest import extract, kind_for


def test_pdf_pages_preserve_empty_pages(tmp_path: Path) -> None:
    doc = pymupdf.open()
    p1 = doc.new_page()
    p1.insert_text((72, 72), "First page content about DocuMind AI.")
    doc.new_page()  # empty page 2
    p3 = doc.new_page()
    p3.insert_text((72, 72), "Third page content with citations.")

    pdf_path = tmp_path / "sample.pdf"
    pdf_path.write_bytes(doc.tobytes())
    doc.close()

    units = extract(pdf_path, kind_for(pdf_path.name))
    assert [u["label"] for u in units] == ["Page 1", "Page 2", "Page 3"]
    assert "First page content" in units[0]["text"]
    assert units[1]["text"] == ""
    assert "Third page content" in units[2]["text"]


def test_pptx_slide_table_group_and_notes(tmp_path: Path) -> None:
    prs = Presentation()
    slide = prs.slides.add_slide(prs.slide_layouts[5])

    # Regular text box
    tb = slide.shapes.add_textbox(Inches(1), Inches(1), Inches(4), Inches(1))
    tb.text_frame.text = "Slide headline text"

    # Table
    tbl_shape = slide.shapes.add_table(2, 2, Inches(1), Inches(2), Inches(4), Inches(1))
    tbl = tbl_shape.table
    tbl.cell(0, 0).text = "Metric"
    tbl.cell(0, 1).text = "Value"
    tbl.cell(1, 0).text = "Accuracy"
    tbl.cell(1, 1).text = "99%"

    # Grouped shape
    grp = slide.shapes.add_group_shape()
    g_tb = grp.shapes.add_textbox(Inches(1), Inches(3.5), Inches(3), Inches(0.8))
    g_tb.text_frame.text = "Grouped shape detail"

    # Speaker notes
    slide.notes_slide.notes_text_frame.text = "Remember to mention citations."

    buf = io.BytesIO()
    prs.save(buf)
    pptx_path = tmp_path / "deck.pptx"
    pptx_path.write_bytes(buf.getvalue())

    units = extract(pptx_path, kind_for(pptx_path.name))
    assert len(units) == 1
    assert units[0]["label"] == "Slide 1"
    text = units[0]["text"]
    assert "Slide headline text" in text
    assert "Metric | Value" in text
    assert "Accuracy | 99%" in text
    assert "Grouped shape detail" in text
    assert "Remember to mention citations." in text


def test_docx_preserves_order_headings_and_tables(tmp_path: Path) -> None:
    doc = Document()
    doc.add_heading("Introduction", level=1)
    doc.add_paragraph("First paragraph before table.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "ColA"
    table.cell(0, 1).text = "ColB"
    table.cell(1, 0).text = "Val1"
    table.cell(1, 1).text = "Val2"
    doc.add_paragraph("Final paragraph after table.")

    buf = io.BytesIO()
    doc.save(buf)
    docx_path = tmp_path / "notes.docx"
    docx_path.write_bytes(buf.getvalue())

    units = extract(docx_path, kind_for(docx_path.name))
    assert len(units) == 1
    assert units[0]["label"] == "Section 1"
    text = units[0]["text"]
    assert "# Introduction" in text
    assert "ColA | ColB" in text
    assert "Val1 | Val2" in text
    # Verify relative order: heading -> paragraph 1 -> table -> paragraph 2
    assert (
        text.index("# Introduction")
        < text.index("First paragraph before table.")
        < text.index("ColA | ColB")
        < text.index("Final paragraph after table.")
    )


def test_xlsx_blocks_of_60_rows(tmp_path: Path) -> None:
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Sales"
    ws.append(["Item", "Qty", "Price"])
    for i in range(1, 66):  # 65 data rows -> rows 2..66 -> 2 blocks (2–61 and 62–66)
        ws.append([f"Item{i}", i, i * 10])

    buf = io.BytesIO()
    wb.save(buf)
    wb.close()
    xlsx_path = tmp_path / "report.xlsx"
    xlsx_path.write_bytes(buf.getvalue())

    units = extract(xlsx_path, kind_for(xlsx_path.name))
    assert len(units) == 2
    assert units[0]["label"] == "Sales \u00b7 rows 2\u201361"
    assert units[1]["label"] == "Sales \u00b7 rows 62\u201366"
    assert units[0]["text"].startswith("Sheet: Sales\nColumns: Item | Qty | Price\nRow 2: Item1 | 1 | 10")
    assert "Row 66: Item65 | 65 | 650" in units[1]["text"]


def test_csv_extraction(tmp_path: Path) -> None:
    csv_path = tmp_path / "data.csv"
    csv_path.write_text("Name,Role\nAlice,Engineer\nBob,Designer\n", encoding="utf-8")

    units = extract(csv_path, kind_for(csv_path.name))
    assert len(units) == 1
    assert units[0]["label"] == "data \u00b7 rows 2\u20133"
    assert "Sheet: data" in units[0]["text"]
    assert "Columns: Name | Role" in units[0]["text"]
    assert "Row 2: Alice | Engineer" in units[0]["text"]
    assert "Row 3: Bob | Designer" in units[0]["text"]


def test_hindi_text_file(tmp_path: Path) -> None:
    hindi_text = "यह दस्तावेज़ DocuMind AI के परीक्षण के लिए है। इसमें हिंदी पाठ शामिल है।"
    txt_path = tmp_path / "hindi.txt"
    txt_path.write_text(hindi_text, encoding="utf-8")

    units = extract(txt_path, kind_for(txt_path.name))
    assert len(units) == 1
    assert units[0]["label"] == "Section 1"
    assert "यह दस्तावेज़ DocuMind AI" in units[0]["text"]


def test_html_strips_script_and_style(tmp_path: Path) -> None:
    html_content = """
    <html>
      <head>
        <style>body { color: red; }</style>
        <script>console.log("ignore me");</script>
      </head>
      <body>
        <h1>DocuMind Title</h1>
        <p>Visible paragraph content for testing.</p>
      </body>
    </html>
    """
    html_path = tmp_path / "page.html"
    html_path.write_text(html_content, encoding="utf-8")

    units = extract(html_path, kind_for(html_path.name))
    assert len(units) == 1
    assert units[0]["label"] == "Section 1"
    assert "DocuMind Title" in units[0]["text"]
    assert "Visible paragraph content for testing." in units[0]["text"]
    assert "console.log" not in units[0]["text"]
    assert "color: red" not in units[0]["text"]


def test_reject_legacy_and_unknown_extensions() -> None:
    for legacy, target in [(".doc", ".docx"), (".ppt", ".pptx"), (".xls", ".xlsx")]:
        with pytest.raises(HTTPException) as exc_info:
            kind_for(f"old{legacy}")
        assert exc_info.value.status_code == 415
        assert target in exc_info.value.detail

    with pytest.raises(HTTPException) as exc_info:
        kind_for("archive.zip")
    assert exc_info.value.status_code == 415
    assert ".pdf" in exc_info.value.detail


def test_reject_blank_pdf_needs_ocr(tmp_path: Path) -> None:
    doc = pymupdf.open()
    doc.new_page()
    blank_pdf = tmp_path / "blank.pdf"
    blank_pdf.write_bytes(doc.tobytes())
    doc.close()

    with pytest.raises(HTTPException) as exc_info:
        extract(blank_pdf, "pdf")
    assert exc_info.value.status_code == 422
    assert "OCR" in exc_info.value.detail


def test_reject_corrupt_docx(tmp_path: Path) -> None:
    bad_docx = tmp_path / "corrupt.docx"
    bad_docx.write_bytes(b"not a valid zip or docx file")

    with pytest.raises(HTTPException) as exc_info:
        extract(bad_docx, "docx")
    assert exc_info.value.status_code == 422
    assert "corrupted" in exc_info.value.detail.lower()
