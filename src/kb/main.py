"""CLI: add documents, ask questions, inspect stats.

Usage:
    python -m kb.main add path/to/doc.md
    python -m kb.main ask "问题？"
    python -m kb.main stats
    python -m kb.main remove doc.md
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_settings
from .generator import answer
from .indexer import DEFAULT_STORE, KnowledgeIndex


def cmd_add(args, index: KnowledgeIndex) -> None:
    path = Path(args.path)
    if not path.exists():
        print(f"文件不存在: {path}", file=sys.stderr)
        sys.exit(1)
    n = index.add_file(path)
    print(f"已索引 {path.name}（{n} 个分块）")


def cmd_ask(args, index: KnowledgeIndex, settings) -> None:
    if not index.chunks:
        print("知识库为空，先用 add 添加文档。", file=sys.stderr)
        sys.exit(1)

    scored = index.search(args.question, top_k=settings.top_k)
    result = answer(settings, args.question, scored)

    if args.show_context:
        print("── 检索到的分块 ──")
        for chunk, score in scored:
            mark = "✚" if chunk.chunk_id in result["cited_chunks"] else " "
            print(f" {mark} {chunk.chunk_id}  (score={score:.4f})  {chunk.preview(60)}")
        print("── 回答 ──")
    print(result["answer"])
    if result["cited_chunks"]:
        print(f"\n引用: {', '.join(result['cited_chunks'])}")
    if result["abstained"]:
        sys.exit(3)


def cmd_stats(_args, index: KnowledgeIndex) -> None:
    s = index.stats()
    print(f"文档源: {s['sources']}  分块: {s['chunks']}  存储: {s['store']}")


def cmd_remove(args, index: KnowledgeIndex) -> None:
    n = index.remove_source(args.source)
    print(f"已移除 {args.source}（{n} 个分块）" if n else f"未找到文档源: {args.source}")


def main() -> None:
    parser = argparse.ArgumentParser(description="RAG 知识库问答")
    sub = parser.add_subparsers(dest="command", required=True)

    p_add = sub.add_parser("add", help="添加文档到知识库")
    p_add.add_argument("path")

    p_ask = sub.add_parser("ask", help="提问")
    p_ask.add_argument("question")
    p_ask.add_argument("--show-context", action="store_true", help="显示检索到的分块与得分")

    sub.add_parser("stats", help="知识库统计")

    p_rm = sub.add_parser("remove", help="按文档名移除")
    p_rm.add_argument("source")

    args = parser.parse_args()
    settings = load_settings()
    index = KnowledgeIndex(DEFAULT_STORE, settings.chunk_size, settings.chunk_overlap)

    {"add": cmd_add, "ask": cmd_ask, "stats": cmd_stats, "remove": cmd_remove}[args.command](
        args, index, settings
    )


if __name__ == "__main__":
    main()
