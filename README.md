# RAG Knowledge Base

一个 **检索增强生成（RAG）** 知识库问答系统：把本地文档切块索引，提问时用**混合检索（BM25 + 字符 n-gram TF-IDF，RRF 融合）**召回相关片段，GLM 只根据召回内容作答并**强制标注引用**，资料不足时**拒答而不是编造**。

> 检索层 100% 本地运行（numpy），不依赖任何 embedding API——当 LLM 网关没有 embedding 模型时依然完整可用。与 `github-copilot-assistant`（单 agent 工具调用）、`mini-dev-team`（多 agent 编排）构成三种不同的 agent 架构模式。

## 它能做什么

```bash
python -m kb.main add examples/rag-notes.md        # 索引文档
python -m kb.main ask "RRF 融合的 k 通常取多少？"   # 带引用的回答
python -m kb.main ask "巴黎奥运会哪年举办？"        # → 知识库中无足够信息。
python -m kb.main stats                            # 知识库统计
python -m kb.main remove rag-notes.md              # 移除文档
```

回答示例（`--show-context` 可看到检索明细）：

```
── 检索到的分块 ──
 ✚ rag-notes.md#2  (score=0.0164)  混合检索（hybrid retrieval）结合了稀疏检索（BM25 关键词匹配）和稠密…
 ✚ langgraph-notes.md#1  (score=0.0081)  LangGraph 是一个用于构建有状态、多 actor 应用的…
── 回答 ──
RRF 融合中 k 常取 60。[rag-notes.md#2]

引用: rag-notes.md#2
```

## 架构

```
                    ┌─ 索引（离线）────────────────────────┐
 文档 ──▶ 分块器 ──▶│ chunk: 段落/句子边界 + 重叠窗口        │
                    │ 存储: data/index.jsonl (JSONL 追加)   │
                    └──────────────┬───────────────────────┘
                                   │
 提问 ──▶┌─ 检索（本地）───────────▼─────────────────────┐
         │ BM25 (词级: ASCII 单词 + CJK 单字)             │
         │ TF-IDF 余弦 (字符 3-gram)                      │
         │      ↓ RRF 倒数排名融合 (k=60)                 │
         └──────────────┬─────────────────────────────────┘
                        │ top-k 片段 + 信号强度门控
                        ▼
         ┌─ 生成（GLM）────────────────────────────────┐
         │ 系统提示: 只用资料块 / 标注 [chunk_id] /      │
         │ 资料不足输出固定拒答句                        │
         │ 后处理: 校验引用 id ∈ 本次召回集合（防伪造）   │
         └──────────────────────────────────────────────┘
```

架构细节与设计决策：[ARCHITECTURE.md](ARCHITECTURE.md)

## 反幻觉的三道闸门

1. **检索信号门控**：融合得分极低（两路检索都几乎没有词面命中）时直接拒答，连 LLM 调用都不发——省钱且不给模型编造的机会。
2. **提示词硬约束**：只允许使用资料块内容；每个事实性陈述必须带 `[chunk_id]` 引用；资料不足输出固定的"知识库中无足够信息"。
3. **引用校验**：答案里出现的每个引用 id 都必须属于本次召回的片段集合，模型伪造的引用会被过滤。

## 实测（evals/run_evals.py）

7/7 通过：5 个可回答问题全部检索命中正确文档且引用有效；2 个知识库外问题（巴黎奥运年份、Python GIL）全部正确拒答，零幻觉。

## 快速开始

```bash
python -m venv .venv
.venv\Scripts\activate           # Windows
pip install -r requirements.txt

copy .env.example .env           # 填 GLM_API_KEY
cd src
..\.venv\Scripts\python -m kb.main add ../examples/rag-notes.md
..\.venv\Scripts\python -m kb.main add ../examples/langgraph-notes.md
..\.venv\Scripts\python -m kb.main ask "RAG 的三个阶段是什么？"
```

## 测试与评测

```bash
pytest -q                        # 11 个离线单元测试（分块/检索/融合/索引/门控）
python -m evals.run_evals        # 7 题端到端评测（含不可回答问题，需 API key）
```

## 项目结构

```
src/kb/
├── config.py     # .env 加载（分块大小/重叠/top_k 可调）
├── chunker.py    # 段落→句子两级分块，带重叠窗口
├── retrieval.py  # BM25 + 字符 n-gram TF-IDF + RRF 融合（纯本地）
├── indexer.py    # 知识库 CRUD + JSONL 持久化 + 检索器缓存
├── generator.py  # 引用式回答合成 + 信号门控 + 引用校验
└── main.py       # CLI: add / ask / stats / remove
examples/         # 两篇示例文档（LangGraph 笔记、RAG 笔记）
evals/            # 端到端评测脚本（5 可答 + 2 不可答）
tests/            # 离线单元测试
```

## 设计要点

- **零 embedding 依赖**：中转站/网关没有 embedding 模型时，BM25（词级精确匹配）+ 字符 3-gram TF-IDF（子词模糊匹配）的混合已能处理中英文混排；换 embedding 只需在 `retrieval.py` 加一个通道进 RRF
- **CJK 感知的分词**：ASCII 单词保持完整、CJK 逐字成 token——比纯空格分词对中文友好得多
- **JSONL 追加式存储**：增量索引不需要全量重写；删除文档时才重写文件
- **可解释的检索**：每个问题的召回片段、融合得分、被引用的块都可打印（`--show-context`），出问题时能定位是检索的锅还是生成的锅
