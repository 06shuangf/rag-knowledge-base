"""Knowledge index: add documents, persist to disk as JSONL, rebuild retriever."""

from __future__ import annotations

import json
from pathlib import Path

from .chunker import Chunk, chunk_text
from .retrieval import HybridRetriever

DEFAULT_STORE = Path(__file__).resolve().parents[2] / "data" / "index.jsonl"


class KnowledgeIndex:
    def __init__(self, store: Path = DEFAULT_STORE, chunk_size: int = 600, overlap: int = 100):
        self.store = Path(store)
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.chunks: list[Chunk] = []
        self.sources: set[str] = set()
        self._retriever: HybridRetriever | None = None
        self._load()

    # ---------- persistence ----------

    def _load(self) -> None:
        if not self.store.exists():
            return
        self.chunks = [
            Chunk(chunk_id=row["chunk_id"], source=row["source"], text=row["text"])
            for row in (
                json.loads(line)
                for line in self.store.read_text(encoding="utf-8").splitlines()
                if line.strip()
            )
        ]
        self.sources = {c.source for c in self.chunks}

    def _append_rows(self, new_chunks: list[Chunk]) -> None:
        self.store.parent.mkdir(parents=True, exist_ok=True)
        with self.store.open("a", encoding="utf-8") as fh:
            for c in new_chunks:
                fh.write(json.dumps(
                    {"chunk_id": c.chunk_id, "source": c.source, "text": c.text},
                    ensure_ascii=False,
                ) + "\n")

    # ---------- operations ----------

    def add_text(self, text: str, source: str) -> int:
        """Chunk and index one document. Returns number of chunks added."""
        if source in self.sources:
            raise ValueError(f"source already indexed: {source} (remove it first)")
        new_chunks = chunk_text(text, source, self.chunk_size, self.overlap)
        self.chunks.extend(new_chunks)
        self.sources.add(source)
        self._append_rows(new_chunks)
        self._retriever = None  # invalidate cached retriever
        return len(new_chunks)

    def add_file(self, path: Path) -> int:
        return self.add_text(Path(path).read_text(encoding="utf-8"), Path(path).name)

    def remove_source(self, source: str) -> int:
        before = len(self.chunks)
        self.chunks = [c for c in self.chunks if c.source != source]
        removed = before - len(self.chunks)
        self.sources.discard(source)
        if removed:
            self.store.parent.mkdir(parents=True, exist_ok=True)
            with self.store.open("w", encoding="utf-8") as fh:
                for c in self.chunks:
                    fh.write(json.dumps(
                        {"chunk_id": c.chunk_id, "source": c.source, "text": c.text},
                        ensure_ascii=False,
                    ) + "\n")
            self._retriever = None
        return removed

    # ---------- retrieval ----------

    @property
    def retriever(self) -> HybridRetriever:
        if self._retriever is None:
            self._retriever = HybridRetriever(self.chunks)
        return self._retriever

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        return self.retriever.search(query, top_k)

    def stats(self) -> dict:
        return {
            "sources": len(self.sources),
            "chunks": len(self.chunks),
            "store": str(self.store),
        }
