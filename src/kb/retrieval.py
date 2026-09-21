"""Hybrid retrieval: BM25 (word-level) + TF-IDF cosine (char n-gram), fused via RRF.

Chinese text has no whitespace, so the two channels complement each other:
BM25 works on extracted tokens (word-ish units and ASCII words), while
char 3-gram TF-IDF catches sub-word matches English tokenizers miss.
Both run purely locally (numpy only), so the system works without any
embedding API - useful when the LLM gateway has no embedding models.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from collections.abc import Iterable

from .chunker import Chunk

_WORD_RE = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]")


def tokenize(text: str) -> list[str]:
    """ASCII words kept whole; each CJK char is one token (unigram baseline)."""
    return _WORD_RE.findall(text.lower())


def char_ngrams(text: str, n: int = 3) -> list[str]:
    cleaned = "".join(text.split()).lower()
    if len(cleaned) < n:
        return [cleaned] if cleaned else []
    return [cleaned[i : i + n] for i in range(len(cleaned) - n + 1)]


class BM25:
    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.doc_lens = [len(d) for d in docs]
        self.avg_len = sum(self.doc_lens) / max(1, len(docs))
        self.doc_tfs = [Counter(d) for d in docs]
        df: Counter = Counter()
        for tf in self.doc_tfs:
            df.update(tf.keys())
        self.n_docs = len(docs)
        self.idf = {
            term: math.log(1 + (self.n_docs - cnt + 0.5) / (cnt + 0.5))
            for term, cnt in df.items()
        }

    def score(self, query_tokens: list[str], index: int) -> float:
        tf = self.doc_tfs[index]
        dl = self.doc_lens[index]
        total = 0.0
        for term in query_tokens:
            if term not in tf:
                continue
            freq = tf[term]
            idf = self.idf.get(term, 0.0)
            total += idf * (freq * (self.k1 + 1)) / (
                freq + self.k1 * (1 - self.b + self.b * dl / max(1e-6, self.avg_len))
            )
        return total


class TfidfCosine:
    """Char 3-gram TF-IDF vectors with cosine similarity (numpy)."""

    def __init__(self, docs: list[list[str]]):
        import numpy as np

        self.vocab: dict[str, int] = {}
        for d in docs:
            for g in d:
                if g not in self.vocab:
                    self.vocab[g] = len(self.vocab)
        self._dim = len(self.vocab)
        self._np = np
        self._build_matrix(docs)

    def _build_matrix(self, docs: list[list[str]]) -> None:
        np = self._np
        n_docs = len(docs)
        self.matrix = np.zeros((n_docs, self._dim), dtype=np.float32)
        for i, d in enumerate(docs):
            counts = Counter(d)
            for term, cnt in counts.items():
                self.matrix[i, self.vocab[term]] = cnt

        # L2-normalized TF rows
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = self.matrix / norms

        # IDF (smooth), applied then re-normalized
        df = np.count_nonzero(self.matrix > 0, axis=0).astype(np.float32)
        idf = np.log(1.0 + (n_docs + 1.0) / (df + 0.5))
        self.matrix = self.matrix * idf
        norms = np.linalg.norm(self.matrix, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.matrix = self.matrix / norms

    def query_vec(self, grams: list[str]):
        np = self._np
        counts = Counter(g for g in grams if g in self.vocab)
        vec = np.zeros(self._dim, dtype=np.float32)
        for term, cnt in counts.items():
            vec[self.vocab[term]] = cnt
        norm = np.linalg.norm(vec)
        return vec / norm if norm > 0 else vec

    def similarities(self, grams: list[str]):
        np = self._np
        return np.asarray(self.matrix @ self.query_vec(grams))


def rrf_fuse(rank_lists: Iterable[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion: score = sum(1 / (k + rank))."""
    scores: dict[str, float] = {}
    for ranking in rank_lists:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        word_docs = [tokenize(c.text) for c in chunks]
        gram_docs = [char_ngrams(c.text) for c in chunks]
        self.bm25 = BM25(word_docs)
        self.tfidf = TfidfCosine(gram_docs)

    def search(self, query: str, top_k: int = 5) -> list[tuple[Chunk, float]]:
        q_tokens = tokenize(query)
        q_grams = char_ngrams(query)

        bm25_scores = [self.bm25.score(q_tokens, i) for i in range(len(self.chunks))]
        bm25_ranking = [
            self.chunks[i].chunk_id
            for i in sorted(range(len(self.chunks)), key=lambda j: bm25_scores[j], reverse=True)
            if bm25_scores[i] > 0
        ]

        cos = self.tfidf.similarities(q_grams)
        cos_ranking = [
            self.chunks[i].chunk_id
            for i in sorted(range(len(self.chunks)), key=lambda j: cos[j], reverse=True)
            if cos[i] > 0
        ]

        fused = rrf_fuse([bm25_ranking, cos_ranking])[:top_k]
        return [(self.by_id[cid], score) for cid, score in fused if cid in self.by_id]
