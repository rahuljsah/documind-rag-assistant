from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from pypdf import PdfReader

TOKEN_RE = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)?")
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "but", "by", "for", "from",
    "has", "have", "in", "is", "it", "its", "of", "on", "or", "that", "the",
    "this", "to", "was", "were", "will", "with", "what", "how", "why", "when",
})


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    source: str
    text: str
    index: int


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS and len(t) > 1]


def extract_text_from_bytes(filename: str, payload: bytes) -> str:
    ext = Path(filename).suffix.lower()
    if ext == ".pdf":
        import io
        reader = PdfReader(io.BytesIO(payload))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    return payload.decode("utf-8", errors="ignore")


def chunk_text(
    text: str,
    source: str,
    chunk_size: int = 420,
    overlap: int = 80,
) -> list[Chunk]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = cleaned.split(" ")
    step = max(1, chunk_size - overlap)
    chunks: list[Chunk] = []
    idx = 0
    for start in range(0, len(words), step):
        window = words[start : start + chunk_size]
        if not window:
            break
        joined = " ".join(window).strip()
        if joined:
            chunks.append(
                Chunk(
                    chunk_id=f"{source}::chunk-{idx}",
                    source=source,
                    text=joined,
                    index=idx,
                )
            )
            idx += 1
        if start + chunk_size >= len(words):
            break
    return chunks
