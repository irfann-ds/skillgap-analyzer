"""Turn an uploaded resume (PDF, DOCX or plain text) into clean text and chunks."""

from __future__ import annotations

import io
import re
from pathlib import Path

import pdfplumber
from docx import Document

SUPPORTED = {".pdf", ".docx", ".txt", ".md"}
_BULLETS = "•●▪◦‣∙·*–—-"


class UnsupportedFileError(ValueError):
    pass


def extract_text(data: bytes, filename: str) -> str:
    """Extract text from file bytes. The file type is taken from the filename."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        text = _pdf_text(data)
    elif suffix == ".docx":
        text = _docx_text(data)
    elif suffix in {".txt", ".md"}:
        text = data.decode("utf-8", errors="replace")
    else:
        raise UnsupportedFileError(f"Unsupported file type '{suffix}'. Use one of {sorted(SUPPORTED)}.")
    return normalize(text)


def extract_file(path: str | Path) -> str:
    path = Path(path)
    return extract_text(path.read_bytes(), path.name)


def _pdf_text(data: bytes) -> str:
    pages = []
    with pdfplumber.open(io.BytesIO(data)) as pdf:
        for page in pdf.pages:
            pages.append(page.extract_text(x_tolerance=1.5) or "")
    return "\n".join(pages)


def _docx_text(data: bytes) -> str:
    doc = Document(io.BytesIO(data))
    parts = [p.text for p in doc.paragraphs]
    for table in doc.tables:  # many resume templates put skills in tables
        for row in table.rows:
            parts.append(" | ".join(cell.text for cell in row.cells))
    return "\n".join(parts)


def fix_broken_ligatures(text: str) -> str:
    """Repair PDFs whose font maps the 'ti' ligature to a capital 'I' (or 'J', ';').

    Word exports with Calibri often do this ("senIment", "ContribuIon").
    A capital I between two lowercase letters is almost never real text, but
    camelCase names exist, so only repair when the pattern is frequent.
    """
    if len(re.findall(r"[a-z]I[a-z]", text)) >= 3:
        text = re.sub(r"(?<=[a-z])[IJ](?=[a-z])", "ti", text)
    if len(re.findall(r"[a-z];[a-z]", text)) >= 2:   # 'Prak;kant', 'Analy;cs'
        text = re.sub(r"(?<=[a-z]);(?=[a-z])", "ti", text)
    return text


def normalize(text: str) -> str:
    text = fix_broken_ligatures(text)
    text = text.replace("\u00ad", "")              # soft hyphens
    text = re.sub(r"-\n(?=[a-z])", "", text)        # words broken across lines
    text = text.replace("\r", "\n").replace("\t", " ")
    text = re.sub(r"[ \u00a0]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk(text: str, min_words: int = 3) -> list[str]:
    """Split resume text into short evidence units: lines/bullets, then sentences.

    These are what layer 2 compares against skill descriptions, and what the
    report shows as evidence.
    """
    chunks: list[str] = []
    for line in _join_wrapped_lines(text.split("\n")):
        for sent in re.split(r"(?<=[.!?;])\s+(?=[A-Z])", line):
            sent = sent.strip()
            if len(sent.split()) >= min_words:
                chunks.append(sent)
    return chunks


_CONTINUES = re.compile(r"([,(&/:+]|\b(and|or|of|with|for|to|in|on|using|the|a|an|via))$", re.I)


def _join_wrapped_lines(lines: list[str]) -> list[str]:
    """Rejoin sentences that the PDF/DOCX layout wrapped onto several lines."""
    out: list[str] = []
    for raw in lines:
        stripped = raw.strip()
        is_bullet = bool(stripped) and stripped[0] in _BULLETS
        line = stripped.lstrip(_BULLETS).strip()
        if not line:
            continue
        if out and not is_bullet and (_CONTINUES.search(out[-1]) or line[0].islower()):
            out[-1] = f"{out[-1]} {line}"
        else:
            out.append(line)
    return out
