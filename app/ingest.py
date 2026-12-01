import csv
from dataclasses import dataclass
import html
import io
import re
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable

import pymupdf
import openpyxl
from docx import Document
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph
from fastapi import HTTPException
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

MAX_SECTION_CHARS = 3000
TABULAR_BLOCK_ROWS = 60
MAX_TABULAR_ROWS = 20_000
MIN_EXTRACTED_CHARS = 20

_EXT_TO_KIND = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".pptx": "pptx",
    ".xlsx": "xlsx",
    ".csv": "csv",
    ".txt": "text",
    ".md": "text",
    ".html": "html",
    ".htm": "html",
}

_LEGACY_EXT_UPGRADE = {
    ".doc": ".docx",
    ".ppt": ".pptx",
    ".xls": ".xlsx",
}


class _HTMLTextExtractor(HTMLParser):
    """Strip HTML tags while ignoring <script> and <style> contents."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in ("script", "style"):
            self._skip_depth += 1
        elif t in ("p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in ("script", "style") and self._skip_depth > 0:
            self._skip_depth -= 1
        elif t in ("p", "div", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6"):
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        raw = "".join(self._parts)
        raw = html.unescape(raw)
        lines = [line.strip() for line in raw.splitlines()]
        return "\n".join(line for line in lines if line)


def kind_for(filename: str) -> str:
    """Map a filename's extension to an ingestion kind or raise HTTP 415."""
    ext = Path(filename).suffix.lower()
    if ext in _EXT_TO_KIND:
        return _EXT_TO_KIND[ext]
    if ext in _LEGACY_EXT_UPGRADE:
        modern = _LEGACY_EXT_UPGRADE[ext]
        raise HTTPException(
            status_code=415,
            detail=f"Legacy '{ext}' files are not supported. Please save the file as '{modern}' and upload again.",
        )
    supported = ", ".join(sorted(_EXT_TO_KIND.keys()))
    raise HTTPException(
        status_code=415,
        detail=f"Unsupported file type '{ext or 'none'}'. Supported types: {supported}.",
    )


def _decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "utf-16", "cp1252", "latin-1"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def _pack_sections(blocks: Iterable[str], max_chars: int = MAX_SECTION_CHARS) -> list[dict[str, str]]:
    """Pack text blocks into ~max_chars units labelled 'Section N'."""
    units: list[dict[str, str]] = []
    buf: list[str] = []
    buf_len = 0

    def flush() -> None:
        nonlocal buf, buf_len
        text = "\n\n".join(buf).strip()
        if text:
            units.append({"label": f"Section {len(units) + 1}", "text": text})
        buf = []
        buf_len = 0

    for block in blocks:
        b = block.strip()
        if not b:
            continue
        # If a single block exceeds max_chars, flush current buffer and split it.
        if len(b) > max_chars:
            flush()
            for start in range(0, len(b), max_chars):
                chunk = b[start : start + max_chars].strip()
                if chunk:
                    units.append({"label": f"Section {len(units) + 1}", "text": chunk})
            continue
        added = len(b) + (2 if buf else 0)
        if buf and buf_len + added > max_chars:
            flush()
        buf.append(b)
        buf_len += len(b) + (2 if len(buf) > 1 else 0)

    flush()
    return units


def _extract_pdf(path: Path) -> list[dict[str, str]]:
    units: list[dict[str, str]] = []
    with pymupdf.open(path) as doc:
        if doc.needs_pass:
            raise ValueError("Password-protected PDF")
        for idx, page in enumerate(doc, start=1):
            text = (page.get_text("text") or "").strip()
            units.append({"label": f"Page {idx}", "text": text})
    return units


def _extract_shape_text(shape) -> list[str]:
    parts: list[str] = []
    if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
        for child in shape.shapes:
            parts.extend(_extract_shape_text(child))
        return parts
    if shape.has_text_frame:
        txt = shape.text_frame.text.strip()
        if txt:
            parts.append(txt)
    if shape.has_table:
        for row in shape.table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                parts.append(" | ".join(cells))
    return parts


def _extract_pptx(path: Path) -> list[dict[str, str]]:
    prs = Presentation(str(path))
    units: list[dict[str, str]] = []
    for idx, slide in enumerate(prs.slides, start=1):
        parts: list[str] = []
        for shape in slide.shapes:
            parts.extend(_extract_shape_text(shape))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append(f"Notes: {notes}")
        units.append({"label": f"Slide {idx}", "text": "\n".join(parts).strip()})
    return units


def _extract_docx(path: Path) -> list[dict[str, str]]:
    doc = Document(str(path))
    blocks: list[str] = []

    for child in doc.element.body.iterchildren():
        if isinstance(child, CT_P):
            para = Paragraph(child, doc)
            text = para.text.strip()
            if not text:
                continue
            style_name = (para.style.name if para.style else "") or ""
            if style_name.lower().startswith("heading"):
                blocks.append(f"# {text}")
            else:
                blocks.append(text)
        elif isinstance(child, CT_Tbl):
            table = Table(child, doc)
            row_lines: list[str] = []
            for row in table.rows:
                cells = [cell.text.strip() for cell in row.cells]
                if any(cells):
                    row_lines.append(" | ".join(cells))
            if row_lines:
                blocks.append("\n".join(row_lines))

    return _pack_sections(blocks)


def _format_cell(val) -> str:
    if val is None:
        return ""
    return str(val).strip()


def _tabular_units_for_rows(
    sheet_name: str,
    rows_iter: Iterable[tuple],
    remaining_budget: int,
) -> tuple[list[dict[str, str]], int]:
    """Convert a sheet's rows into 60-row units, returning (units, rows_consumed)."""
    it = iter(rows_iter)
    header_raw = next(it, None)
    if header_raw is None:
        return [], 0

    headers = [_format_cell(c) for c in header_raw]
    header_line = f"Columns: {' | '.join(headers)}"
    units: list[dict[str, str]] = []
    consumed = 1  # header row

    block_lines: list[str] = []
    block_start_row: int | None = None
    block_end_row: int | None = None

    def flush_block() -> None:
        nonlocal block_lines, block_start_row, block_end_row
        if not block_lines or block_start_row is None or block_end_row is None:
            return
        text = "\n".join([f"Sheet: {sheet_name}", header_line, *block_lines])
        units.append(
            {
                "label": f"{sheet_name} \u00b7 rows {block_start_row}\u2013{block_end_row}",
                "text": text,
            }
        )
        block_lines = []
        block_start_row = None
        block_end_row = None

    for row_idx, row in enumerate(it, start=2):
        if consumed >= remaining_budget:
            break
        consumed += 1
        cells = [_format_cell(c) for c in row]
        if not any(cells):
            continue
        if block_start_row is None:
            block_start_row = row_idx
        block_end_row = row_idx
        block_lines.append(f"Row {row_idx}: {' | '.join(cells)}")
        if len(block_lines) >= TABULAR_BLOCK_ROWS:
            flush_block()

    flush_block()
    return units, consumed


def _extract_xlsx(path: Path) -> list[dict[str, str]]:
    wb = openpyxl.load_workbook(filename=str(path), read_only=True, data_only=True)
    units: list[dict[str, str]] = []
    budget = MAX_TABULAR_ROWS
    try:
        for sheet_name in wb.sheetnames:
            if budget <= 0:
                break
            ws = wb[sheet_name]
            sheet_units, used = _tabular_units_for_rows(
                sheet_name,
                ws.iter_rows(values_only=True),
                budget,
            )
            units.extend(sheet_units)
            budget -= used
    finally:
        wb.close()
    return units


def _extract_csv(path: Path) -> list[dict[str, str]]:
    raw_text = _decode_text(path.read_bytes())
    reader = csv.reader(io.StringIO(raw_text))
    sheet_name = path.stem or "CSV"
    units, _ = _tabular_units_for_rows(sheet_name, reader, MAX_TABULAR_ROWS)
    return units


def _extract_text(path: Path) -> list[dict[str, str]]:
    content = _decode_text(path.read_bytes())
    blocks = re.split(r"\r?\n\s*\r?\n", content)
    return _pack_sections(blocks)


def _extract_html(path: Path) -> list[dict[str, str]]:
    content = _decode_text(path.read_bytes())
    parser = _HTMLTextExtractor()
    parser.feed(content)
    parser.close()
    text = parser.get_text()
    blocks = text.splitlines()
    return _pack_sections(blocks)


def extract(path: Path | str, kind: str) -> list[dict[str, str]]:
    """Extract citation-ready units from a file, raising HTTP 422 on failure or empty text."""
    file_path = Path(path)
    extractors = {
        "pdf": _extract_pdf,
        "pptx": _extract_pptx,
        "docx": _extract_docx,
        "xlsx": _extract_xlsx,
        "csv": _extract_csv,
        "text": _extract_text,
        "html": _extract_html,
    }
    fn = extractors.get(kind)
    if fn is None:
        raise HTTPException(status_code=415, detail=f"Unsupported kind '{kind}'.")

    try:
        units = fn(file_path)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail="Couldn't read this file; it may be corrupted or password-protected.",
        ) from exc

    total_chars = sum(len(u["text"].strip()) for u in units)
    if total_chars < MIN_EXTRACTED_CHARS:
        raise HTTPException(
            status_code=422,
            detail=(
                "Extracted text is too short (under 20 characters). "
                "Scanned or image-only PDFs need OCR, which is not supported yet."
            ),
        )
    return units


@dataclass
class Chunk:
    unit: int
    index: int
    text: str


_HYPHEN_BREAK_RE = re.compile(r"(\w)-\s*\r?\n\s*(\w)")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=।)\s*|(?<=[.!?])\s+")


def _clean_prose(text: str) -> str:
    text = text.replace("\u00ad", "")
    return _HYPHEN_BREAK_RE.sub(r"\1\2", text)


def _hard_split(text: str, size: int, overlap: int) -> list[str]:
    if len(text) <= size:
        return [text]
    step = max(1, size - overlap)
    parts: list[str] = []
    start = 0
    while start < len(text):
        parts.append(text[start : start + size])
        if start + size >= len(text):
            break
        start += step
    return parts


def _chunk_prose(text: str, size: int, overlap: int) -> list[str]:
    cleaned = _clean_prose(text).strip()
    if not cleaned:
        return []

    # Build atomic pieces (sentences <= size, hard-splitting any oversized sentence).
    pieces: list[str] = []
    for para in re.split(r"\r?\n\s*\r?\n", cleaned):
        para = para.strip()
        if not para:
            continue
        for sent in _SENTENCE_SPLIT_RE.split(para):
            sent = re.sub(r"\s+", " ", sent).strip()
            if not sent:
                continue
            pieces.extend(_hard_split(sent, size, overlap))

    if not pieces:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for piece in pieces:
        sep = 1 if current else 0
        if current and current_len + sep + len(piece) > size:
            chunk_text = " ".join(current)
            chunks.append(chunk_text)

            # Carry over up to `overlap` trailing characters into the next chunk.
            carry: list[str] = []
            carry_len = 0
            if overlap > 0:
                for prev in reversed(current):
                    needed = len(prev) + (1 if carry else 0)
                    if carry_len + needed <= overlap:
                        carry.insert(0, prev)
                        carry_len += needed
                    else:
                        break
                if not carry:
                    tail = chunk_text[-overlap:].lstrip()
                    if tail:
                        carry = [tail]
                        carry_len = len(tail)

            # Ensure carry + " " + piece still fits within `size`.
            max_carry = size - len(piece) - (1 if piece else 0)
            if max_carry <= 0:
                carry = []
                carry_len = 0
            elif carry_len > max_carry:
                joined_carry = " ".join(carry)[-max_carry:].lstrip()
                carry = [joined_carry] if joined_carry else []
                carry_len = len(joined_carry)

            current = carry
            current_len = carry_len

        current.append(piece)
        current_len += (1 if len(current) > 1 else 0) + len(piece)

    if current:
        chunks.append(" ".join(current))

    return chunks


def _chunk_table(text: str, size: int) -> list[str]:
    lines = [line for line in text.splitlines() if line.strip()]
    if len(lines) <= 2:
        return ["\n".join(lines)] if lines else []

    header = "\n".join(lines[:2])
    data_lines = lines[2:]
    chunks: list[str] = []
    batch: list[str] = []
    batch_len = len(header)

    for row_line in data_lines:
        added = 1 + len(row_line)
        if batch and batch_len + added > size:
            chunks.append(header + "\n" + "\n".join(batch))
            batch = []
            batch_len = len(header)
        batch.append(row_line)
        batch_len += added

    if batch:
        chunks.append(header + "\n" + "\n".join(batch))

    return chunks


def chunk_units(
    units: list[dict[str, str]],
    kind: str,
    size: int,
    overlap: int,
) -> list[Chunk]:
    """Chunk extracted units into retrieval-sized Chunk objects."""
    result: list[Chunk] = []
    running_idx = 0
    is_table = kind in ("xlsx", "csv")

    for unit_num, unit in enumerate(units, start=1):
        text = (unit.get("text") or "").strip()
        if len(text) < MIN_EXTRACTED_CHARS:
            continue
        piece_texts = _chunk_table(text, size) if is_table else _chunk_prose(text, size, overlap)
        for piece in piece_texts:
            result.append(Chunk(unit=unit_num, index=running_idx, text=piece))
            running_idx += 1

    return result


MAX_PASTED_TEXT_CHARS = 2_000_000


def extract_pasted_text(text: str) -> list[dict[str, str]]:
    """Pack pasted text into Section units, enforcing min and max character thresholds."""
    stripped = text.strip()
    if len(stripped) < MIN_EXTRACTED_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"Text must be at least {MIN_EXTRACTED_CHARS} characters.",
        )
    if len(text) > MAX_PASTED_TEXT_CHARS:
        raise HTTPException(
            status_code=422,
            detail=f"Text must be at most {MAX_PASTED_TEXT_CHARS:,} characters.",
        )
    blocks = re.split(r"\r?\n\s*\r?\n", text)
    return _pack_sections(blocks)


def pdf_outline(path: Path, total_units: int) -> list[dict]:
    """Return level 1-2 PDF bookmarks as chapters with start/end unit numbers."""
    if total_units <= 0 or not path.exists():
        return []
    try:
        with pymupdf.open(path) as doc:
            toc = doc.get_toc(simple=True)
    except Exception:
        return []

    bookmarks = [
        (int(level), str(title).strip(), int(page))
        for level, title, page in toc
        if level in (1, 2) and 1 <= int(page) <= total_units and str(title).strip()
    ]
    if not bookmarks:
        return []

    chapters: list[dict] = []
    for idx, (level, title, start_page) in enumerate(bookmarks):
        if idx + 1 < len(bookmarks):
            next_page = bookmarks[idx + 1][2]
            end_page = max(start_page, next_page - 1)
        else:
            end_page = total_units
        chapters.append(
            {
                "title": title,
                "start": start_page,
                "end": end_page,
                "level": level,
            }
        )
    return chapters
