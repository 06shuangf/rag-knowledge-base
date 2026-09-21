"""Chunker: split documents into overlapping chunks at paragraph/sentence boundaries."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Chunk:
    chunk_id: str          # e.g. "doc1.md#3" (document name + chunk number)
    source: str            # document name/path as added
    text: str

    def preview(self, width: int = 80) -> str:
        one_line = " ".join(self.text.split())
        return one_line[:width] + ("…" if len(one_line) > width else "")


def _split_paragraphs(text: str) -> list[str]:
    return [p.strip() for p in text.split("\n\n") if p.strip()]


def _split_sentences(paragraph: str) -> list[str]:
    parts: list[str] = []
    buf = ""
    for ch in paragraph:
        buf += ch
        if ch in "。！？；.!?;":
            parts.append(buf.strip())
            buf = ""
    if buf.strip():
        parts.append(buf.strip())
    return [p for p in parts if p]


def chunk_text(text: str, source: str, chunk_size: int = 600, overlap: int = 100) -> list[Chunk]:
    """Greedily pack paragraphs (then sentences) into chunks of ~chunk_size chars."""
    chunks: list[Chunk] = []
    current: list[str] = []
    current_len = 0

    def flush() -> None:
        nonlocal current, current_len
        if not current:
            return
        body = "\n\n".join(current)
        chunks.append(
            Chunk(
                chunk_id=f"{source}#{len(chunks) + 1}",
                source=source,
                text=body,
            )
        )
        # keep tail for overlap
        if overlap > 0:
            tail = body[-overlap:]
            current = [tail] if tail.strip() else []
            current_len = len(tail)
        else:
            current, current_len = [], 0

    for para in _split_paragraphs(text):
        if len(para) > chunk_size:
            # oversized paragraph: pack sentence by sentence
            for sent in _split_sentences(para):
                if current_len + len(sent) > chunk_size and current:
                    flush()
                current.append(sent)
                current_len += len(sent) + 2
            continue
        if current_len + len(para) > chunk_size and current:
            flush()
        current.append(para)
        current_len += len(para) + 2

    if current:
        # flush without adding another overlap tail
        body = "\n\n".join(current)
        chunks.append(Chunk(chunk_id=f"{source}#{len(chunks) + 1}", source=source, text=body))

    return chunks
