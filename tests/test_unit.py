"""Offline unit tests: chunker, retrieval, indexer, generator guards."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kb.chunker import chunk_text  # noqa: E402
from kb.generator import enough_signal  # noqa: E402
from kb.indexer import KnowledgeIndex  # noqa: E402
from kb.retrieval import BM25, TfidfCosine, char_ngrams, rrf_fuse, tokenize  # noqa: E402

DOC_A = (
    "LangGraph 是一个用于构建有状态、多 actor 应用的框架。\n\n"
    "它的核心抽象是状态图 StateGraph。节点是执行单元，边定义执行顺序，"
    "条件边可以根据状态动态选择下一个节点，这是实现循环和分支的基础。\n\n"
    "create_react_agent 是预置构造器，一行代码创建带工具调用的 ReAct 循环 agent。"
)

DOC_B = (
    "RAG（检索增强生成）把外部知识检索与大模型生成结合。\n\n"
    "流水线分三阶段：索引（分块、向量化、入库）、检索（相似度或 BM25）、"
    "生成（把片段拼进提示词并要求标注引用）。\n\n"
    "混合检索用 RRF 融合倒数排名，k 常取 60。"
)


# ---------- chunker ----------

def test_chunk_ids_and_sizes():
    chunks = chunk_text(DOC_A, "a.md", chunk_size=100, overlap=20)
    assert len(chunks) >= 2
    assert all(c.chunk_id.startswith("a.md#") for c in chunks)
    assert [c.chunk_id for c in chunks] == ["a.md#1", "a.md#2", "a.md#3"][: len(chunks)]
    # overlap: second chunk starts with tail of first chunk's text
    if len(chunks) >= 2:
        tail = chunks[0].text[-20:]
        assert chunks[1].text.startswith(tail.strip()[:5]) or tail.strip()[:5] in chunks[1].text


def test_oversized_paragraph_split_by_sentence():
    long_para = "第一句话。" * 50  # one huge paragraph
    chunks = chunk_text(long_para, "big.md", chunk_size=80, overlap=10)
    assert len(chunks) > 1


# ---------- retrieval primitives ----------

def test_tokenize_mixed_language():
    toks = tokenize("LangGraph 是状态图框架 StateGraph")
    assert "langgraph" in toks and "stategraph" in toks
    assert "是" in toks and "图" in toks


def test_char_ngrams():
    grams = char_ngrams("abcd", 3)
    assert grams == ["abc", "bcd"]


def test_bm25_ranks_relevant_doc_first():
    docs = [tokenize(t) for t in (DOC_A, DOC_B)]
    bm25 = BM25(docs)
    score_a = bm25.score(tokenize("什么是条件边"), 0)
    score_b = bm25.score(tokenize("什么是条件边"), 1)
    assert score_a > score_b


def test_rrf_fuse_prefers_dual_channel_hits():
    only_a = ["a", "x", "y"]
    only_b = ["b", "x", "z"]
    fused = rrf_fuse([only_a, only_b])
    top_id = fused[0][0]
    assert top_id == "x"  # appears in both channels


def test_tfidf_cosine_relevant_doc_wins():
    docs = [char_ngrams(t) for t in (DOC_A, DOC_B)]
    tfidf = TfidfCosine(docs)
    sims = tfidf.similarities(char_ngrams("RRF 倒数排名融合 k 取多少"))
    assert sims[1] > sims[0]


# ---------- indexer (tmp store) ----------

def test_indexer_add_remove_roundtrip(tmp_path):
    idx = KnowledgeIndex(tmp_path / "ix.jsonl", chunk_size=200, overlap=20)
    n = idx.add_text(DOC_A, "a.md")
    assert n >= 1 and "a.md" in idx.sources

    # reload from disk
    idx2 = KnowledgeIndex(tmp_path / "ix.jsonl", chunk_size=200, overlap=20)
    assert len(idx2.chunks) == len(idx.chunks)

    hits = idx2.search("ReAct 循环", top_k=2)
    assert hits
    assert all(chunk.source == "a.md" for chunk, _ in hits)

    removed = idx2.remove_source("a.md")
    assert removed == len(idx.chunks) and idx2.chunks == []


def test_indexer_duplicate_source_rejected(tmp_path):
    idx = KnowledgeIndex(tmp_path / "ix.jsonl")
    idx.add_text(DOC_A, "a.md")
    with pytest.raises(ValueError, match="already indexed"):
        idx.add_text(DOC_B, "a.md")


# ---------- generator guards ----------

def test_enough_signal_rejects_empty():
    assert enough_signal([]) is False


def test_enough_signal_accepts_normal_hit():
    chunks = chunk_text(DOC_A, "a.md", chunk_size=200, overlap=20)
    assert enough_signal([(chunks[0], 0.02)]) is True
