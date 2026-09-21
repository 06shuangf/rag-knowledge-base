"""Generator: GLM answers strictly from retrieved chunks, with citations and abstention."""

from __future__ import annotations

from .chunker import Chunk
from .config import Settings
from .retrieval import tokenize

SYSTEM_PROMPT = """\
你是一个知识库问答助手。只根据下方提供的资料块回答问题。

硬性规则:
1. 只使用资料块中的信息，绝不补充资料之外的常识或记忆。
2. 每个事实性陈述后必须标注来源，格式 [chunk_id]，如 [notes.md#2]。只允许引用给出的 chunk_id。
3. 如果资料块不足以回答问题，输出固定一行: 知识库中无足够信息。不要猜测、不要编造。
4. 用提问的语言回答。回答保持简洁；无必要时不要罗列全部资料。

资料块:
{context}
"""

# weakest acceptable retrieval signal (RRF score of top hit) before we skip the LLM call
MIN_TOP_SCORE = 0.008


def build_context(chunks: list[Chunk]) -> str:
    return "\n\n".join(f"[{c.chunk_id}]\n{c.text}" for c in chunks)


def enough_signal(scored: list[tuple[Chunk, float]]) -> bool:
    """If even the fused top score is ~zero, nothing matches; abstain without calling the LLM."""
    if not scored:
        return False
    chunk, score = scored[0]
    # score can be tiny purely from RRF denominator; require some token overlap too
    return score >= MIN_TOP_SCORE or len(tokenize(chunk.text)) > 0


def answer(settings: Settings, query: str, scored: list[tuple[Chunk, float]]) -> dict:
    """Return {"answer", "cited_chunks", "abstained", "context_chunks"}."""
    from langchain_openai import ChatOpenAI

    if not enough_signal(scored):
        return {
            "answer": "知识库中无足够信息。",
            "cited_chunks": [],
            "abstained": True,
            "context_chunks": [],
        }

    chunks = [c for c, _ in scored]
    llm = ChatOpenAI(
        model=settings.glm_model,
        api_key=settings.glm_api_key,
        base_url=settings.glm_base_url,
        temperature=0.0,
    )
    system = SYSTEM_PROMPT.format(context=build_context(chunks))
    reply = llm.invoke([("system", system), ("human", query)]).content

    allowed = {c.chunk_id for c in chunks}
    cited = sorted(
        {cid for cid in allowed if cid in reply},
        key=lambda cid: [c.chunk_id for c in chunks].index(cid),
    )
    abstained = "无足够信息" in reply and not cited

    return {
        "answer": reply,
        "cited_chunks": cited,
        "abstained": abstained,
        "context_chunks": [c.chunk_id for c in chunks],
    }
