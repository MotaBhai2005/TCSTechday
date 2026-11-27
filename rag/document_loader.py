"""Document text extraction and boundary-aware chunking utilities."""

from __future__ import annotations

import io
import json
from dataclasses import dataclass
from pathlib import Path

from docx import Document as DocxDocument
from pypdf import PdfReader

SUPPORTED_EXTENSIONS = {".txt", ".md", ".csv", ".json", ".pdf", ".docx", ".py", ".log"}


@dataclass
class Chunk:
    """A single text chunk derived from an ingested document."""

    doc_id: str
    filename: str
    chunk_index: int
    text: str


def _decode_text(raw_bytes: bytes) -> str:
    for encoding in ("utf-8", "utf-8-sig", "cp1252", "latin-1"):
        try:
            return raw_bytes.decode(encoding)
        except UnicodeDecodeError:
            continue
    return raw_bytes.decode("utf-8", errors="replace")


def extract_text_from_bytes(filename: str, raw_bytes: bytes) -> str:
    """Extract plain text from supported document formats."""
    ext = Path(filename).suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file type '{ext}'. Supported types: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    if ext == ".pdf":
        reader = PdfReader(io.BytesIO(raw_bytes))
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"[Page {idx}]\n{text}")
        return "\n\n".join(pages)

    if ext == ".docx":
        doc = DocxDocument(io.BytesIO(raw_bytes))
        paragraphs = [p.text.strip() for p in doc.paragraphs if p.text.strip()]
        return "\n\n".join(paragraphs)

    if ext == ".json":
        text = _decode_text(raw_bytes).strip()
        try:
            parsed = json.loads(text)
            return json.dumps(parsed, indent=2, ensure_ascii=False)
        except json.JSONDecodeError:
            return text

    return _decode_text(raw_bytes)


def _find_split_point(text: str, start: int, max_end: int) -> int:
    """Prefer splitting on paragraph, newline, sentence, or whitespace boundaries."""
    if max_end >= len(text):
        return len(text)

    window = text[start:max_end]
    min_offset = len(window) // 2
    for sep in ("\n\n", "\n", ". ", "? ", "! ", " "):
        pos = window.rfind(sep, min_offset)
        if pos != -1:
            return start + pos + len(sep)
    return max_end


def chunk_text(
    text: str,
    doc_id: str,
    filename: str,
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> list[Chunk]:
    """Split text into overlapping chunks suitable for embedding and retrieval."""
    cleaned = "\n".join(line.rstrip() for line in text.strip().splitlines()).strip()
    if not cleaned:
        return []

    if chunk_size < 100:
        raise ValueError("chunk_size must be at least 100 characters.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size.")

    chunks: list[Chunk] = []
    start = 0
    length = len(cleaned)
    idx = 0

    while start < length:
        max_end = min(start + chunk_size, length)
        end = _find_split_point(cleaned, start, max_end)
        if end <= start:
            end = max_end

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(
                Chunk(
                    doc_id=doc_id,
                    filename=filename,
                    chunk_index=idx,
                    text=piece,
                )
            )
            idx += 1

        if end >= length:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks
