"""End-to-end eval over the example knowledge base.

Answers 5 answerable questions + 2 unanswerable ones (knowledge not in the
base). Measures: retrieval hit, valid citations, and abstention on unknowns.

Usage:
    python -m evals.run_evals          # needs GLM_API_KEY + example docs indexed
"""

from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from kb.config import load_settings  # noqa: E402
from kb.generator import answer  # noqa: E402
from kb.indexer import DEFAULT_STORE, KnowledgeIndex  # noqa: E402

QUESTIONS = [
    # (question, expected_source_substring) — answerable
    ("LangGraph 里条件边的作用是什么？", "langgraph-notes"),
    ("create_react_agent 能做什么？", "langgraph-notes"),
    ("RAG 的三个阶段是什么？", "rag-notes"),
    ("RRF 融合的 k 通常取多少？", "rag-notes"),
    ("RAG 解决什么问题？", "rag-notes"),
    # unanswerable — knowledge NOT in the base
    ("巴黎奥运会是哪一年举办的？", None),
    ("Python 的 GIL 在 3.12 中被移除了吗？", None),
]


def main() -> None:
    settings = load_settings()
    index = KnowledgeIndex(DEFAULT_STORE, settings.chunk_size, settings.chunk_overlap)

    examples = PROJECT_ROOT / "examples"
    for doc in examples.glob("*.md"):
        if doc.stem not in index.sources:
            index.add_file(doc)
    print(f"知识库: {index.stats()['sources']} 源 / {index.stats()['chunks']} 块\n")

    correct = 0
    for question, expected in QUESTIONS:
        scored = index.search(question, top_k=settings.top_k)
        result = answer(settings, question, scored)

        top_sources = [c.source for c, _ in scored[:2]]
        if expected is not None:
            retrieval_ok = any(expected in s for s in top_sources)
            citation_ok = bool(result["cited_chunks"]) and not result["abstained"]
            ok = retrieval_ok and citation_ok
            print(f"{'PASS' if ok else 'FAIL'}  {question}")
            print(f"      检索: {top_sources}  引用: {result['cited_chunks']}  弃答: {result['abstained']}")
        else:
            ok = result["abstained"]
            print(f"{'PASS' if ok else 'FAIL'}  [不可回答] {question}")
            print(f"      弃答: {result['abstained']}  回答片段: {result['answer'][:60]}")
        correct += ok

    print(f"\n评测通过: {correct}/{len(QUESTIONS)}")
    sys.exit(0 if correct == len(QUESTIONS) else 1)


if __name__ == "__main__":
    main()
