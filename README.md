# RAG Knowledge Base

一个把本地笔记索引后再提问的命令行知识库。文档切块后写入本地索引，检索时融合 BM25 字词匹配与字符 3-gram TF-IDF 相似度，再将召回片段交给 GLM 生成带片段引用的回答；检索本身不调用 embedding API。

仓库仅随附两篇示例语料：[`examples/rag-notes.md`](examples/rag-notes.md) 和 [`examples/langgraph-notes.md`](examples/langgraph-notes.md)。它们只用于演示索引、检索与问答流程；小样本不能证明系统在规模化或复杂真实资料上的检索准确率和回答可靠性。

## 快速开始

以下命令在 Windows 命令提示符中执行，先进入本项目根目录：

```bat
py -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
copy .env.example .env
```

在 `.env` 中填写必需的 `GLM_API_KEY`，然后进入 `src`：

```bat
cd src
..\.venv\Scripts\python -m kb.main add ../examples/rag-notes.md
..\.venv\Scripts\python -m kb.main ask "RRF 融合的 k 通常取多少？" --show-context
..\.venv\Scripts\python -m kb.main stats
```

也可添加 `../examples/langgraph-notes.md`，用 `..\.venv\Scripts\python -m kb.main remove rag-notes.md` 按来源名移除。来源以文件 basename 标识；重新索引同名文件前应先移除旧来源。

## 检索与边界

- 索引保存于本地 `data/index.jsonl`；`CHUNK_SIZE`、`CHUNK_OVERLAP`、`TOP_K` 默认分别为 600、100、5，可在 `.env` 中调整。
- BM25 与字符 3-gram TF-IDF 的结果通过 RRF 融合；`ask` 可用 `--show-context` 展示召回片段。
- 生成提示要求依据片段回答并引用 chunk ID；后处理只检查引用 ID 是否属于召回集合，**不验证回答中的事实是否真实**。空库提问和拒答分别以非零状态退出。
- 本地索引与检索不需要 embedding 服务，但问答生成仍需 GLM API；不能把引用检查理解为“零幻觉”保证。

实现细节见 [ARCHITECTURE.md](ARCHITECTURE.md)。离线单元测试可从项目根目录运行 `.\.venv\Scripts\python -m pytest -q tests/test_unit.py`。
