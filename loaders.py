"""Document loaders: PDF, DOCX, TXT, CSV and PPTX with page/section metadata."""

from __future__ import annotations

import csv
import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from config import ALLOWED_DOCUMENT_EXTENSIONS

CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150
CSV_ROWS_PER_SEGMENT = 25


class DocumentError(ValueError):
    """Raised for unsupported, empty, oversized or corrupted documents."""


@dataclass(frozen=True)
class Segment:
    """A piece of source text that shares one location (page, slide, section)."""

    text: str
    page: Optional[int] = None
    section: str = ""


@dataclass(frozen=True)
class Chunk:
    text: str
    page: Optional[int]
    section: str


def validate_upload(filename: str, size_bytes: int, max_mb: int) -> str:
    """Return the lowercase extension or raise DocumentError."""
    ext = Path(filename or "").suffix.lower()
    if ext not in ALLOWED_DOCUMENT_EXTENSIONS:
        allowed = ", ".join(e.lstrip(".").upper() for e in ALLOWED_DOCUMENT_EXTENSIONS)
        raise DocumentError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}.")
    if size_bytes <= 0:
        raise DocumentError("The file is empty.")
    if size_bytes > max_mb * 1024 * 1024:
        raise DocumentError(f"The file is larger than the {max_mb} MB limit.")
    return ext


def _load_pdf(raw: bytes) -> List[Segment]:
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted:
            try:
                if not reader.decrypt(""):
                    raise DocumentError("The PDF is password protected.")
            except DocumentError:
                raise
            except Exception as exc:
                raise DocumentError("The PDF is encrypted and cannot be read.") from exc
        segments = []
        for number, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                segments.append(Segment(text=text, page=number, section=f"Page {number}"))
        return segments
    except DocumentError:
        raise
    except (PyPdfError, Exception) as exc:
        raise DocumentError(f"The PDF is corrupted or unreadable ({type(exc).__name__}).") from exc


def _load_docx(raw: bytes) -> List[Segment]:
    from docx import Document

    try:
        doc = Document(io.BytesIO(raw))
    except Exception as exc:
        raise DocumentError(f"The DOCX file is corrupted or unreadable ({type(exc).__name__}).") from exc

    segments: List[Segment] = []
    heading = ""
    buffer: List[str] = []

    def flush() -> None:
        text = "\n".join(buffer).strip()
        if text:
            segments.append(Segment(text=text, section=heading))
        buffer.clear()

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if not text:
            continue
        style = (paragraph.style.name or "") if paragraph.style is not None else ""
        if style.lower().startswith("heading") or style.lower() == "title":
            flush()
            heading = text[:120]
            buffer.append(text)
        else:
            buffer.append(text)
    flush()

    for index, table in enumerate(doc.tables, start=1):
        rows = []
        for row in table.rows:
            cells = [cell.text.strip() for cell in row.cells]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            segments.append(Segment(text="\n".join(rows), section=f"Table {index}"))
    return segments


def _decode_text(raw: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-16"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1", errors="replace")


def _load_txt(raw: bytes) -> List[Segment]:
    text = _decode_text(raw).strip()
    return [Segment(text=text)] if text else []


def _load_csv(raw: bytes) -> List[Segment]:
    text = _decode_text(raw)
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=",;\t|")
    except csv.Error:
        dialect = csv.excel
    try:
        rows = list(csv.reader(io.StringIO(text), dialect))
    except csv.Error as exc:
        raise DocumentError("The CSV file could not be parsed.") from exc
    rows = [r for r in rows if any(c.strip() for c in r)]
    if not rows:
        return []
    header, body = rows[0], rows[1:]
    segments = []
    for start in range(0, max(len(body), 1), CSV_ROWS_PER_SEGMENT):
        group = body[start : start + CSV_ROWS_PER_SEGMENT]
        lines = []
        for offset, row in enumerate(group, start=start + 2):
            pairs = [f"{h.strip() or 'col'}: {v.strip()}" for h, v in zip(header, row) if v.strip()]
            lines.append(f"Row {offset}: " + "; ".join(pairs))
        if not group:
            lines = ["Columns: " + ", ".join(header)]
        end = start + len(group) + 1
        segments.append(Segment(text="\n".join(lines), section=f"Rows {start + 2}-{max(end, 2)}"))
    segments.insert(0, Segment(text="Columns: " + ", ".join(h.strip() for h in header), section="Header"))
    return segments


def _load_pptx(raw: bytes) -> List[Segment]:
    from pptx import Presentation

    try:
        presentation = Presentation(io.BytesIO(raw))
    except Exception as exc:
        raise DocumentError(f"The PPTX file is corrupted or unreadable ({type(exc).__name__}).") from exc

    segments = []
    for number, slide in enumerate(presentation.slides, start=1):
        parts = []
        for shape in slide.shapes:
            if getattr(shape, "has_text_frame", False) and shape.has_text_frame:
                text = shape.text_frame.text.strip()
                if text:
                    parts.append(text)
            if getattr(shape, "has_table", False) and shape.has_table:
                for row in shape.table.rows:
                    cells = [c.text.strip() for c in row.cells]
                    if any(cells):
                        parts.append(" | ".join(cells))
        if slide.has_notes_slide and slide.notes_slide.notes_text_frame is not None:
            notes = slide.notes_slide.notes_text_frame.text.strip()
            if notes:
                parts.append("Notes: " + notes)
        if parts:
            segments.append(Segment(text="\n".join(parts), page=number, section=f"Slide {number}"))
    return segments


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_txt,
    ".csv": _load_csv,
    ".pptx": _load_pptx,
}


def extract_segments(filename: str, raw: bytes, max_mb: int = 25) -> List[Segment]:
    """Validate and extract located text segments from an uploaded document."""
    ext = validate_upload(filename, len(raw), max_mb)
    segments = _LOADERS[ext](raw)
    if not segments:
        raise DocumentError(
            "No readable text was found. The file may be empty or a scanned document that needs OCR."
        )
    return segments


def _normalise(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\x00", "")
    text = re.sub(r"[ \t]+", " ", text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_segments(
    segments: List[Segment], chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP
) -> List[Chunk]:
    """Split segments into overlapping chunks that keep their page/section metadata.

    Splits prefer paragraph, then sentence, then word boundaries.
    """
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks: List[Chunk] = []
    for segment in segments:
        text = _normalise(segment.text)
        if not text:
            continue
        start = 0
        while start < len(text):
            end = min(start + chunk_size, len(text))
            if end < len(text):
                window = text[start:end]
                cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("\n"), window.rfind(" "))
                if cut > chunk_size * 0.5:
                    end = start + cut + 1
            piece = text[start:end].strip()
            if piece:
                chunks.append(Chunk(text=piece, page=segment.page, section=segment.section))
            if end >= len(text):
                break
            start = max(end - overlap, start + 1)
    return chunks
