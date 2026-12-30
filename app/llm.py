"""LLM 调用、强溯源 Prompt 与异常降级模块（核心函数 3：ask_with_fallback）."""

import os
from typing import List, Dict, Tuple

import httpx
from dotenv import load_dotenv

load_dotenv(override=False)

SYSTEM_PROMPT = """你是郑州 AI/Python 实习知识库问答助手。请严格遵守以下规则：
1. 只能依据下面提供的【参考片段】回答问题，严禁编造或使用片段外的信息。
2. 如果参考片段里没有足够依据回答问题，请直接回答：“语料中未找到足够依据，无法回答该问题。”
3. 每个关键结论后面必须标注出处，格式为：[来源文件名 | 切片编号]。
4. 回答末尾附一段“原文依据”，摘抄最关键的 1-2 句原文。"""


def _build_context(sources: List[Dict]) -> str:
    blocks = []
    for s in sources:
        blocks.append(f"[{s['source_file']} | {s['chunk_id']}]\n{s['content']}")
    return "\n\n---\n\n".join(blocks)


def _format_fallback(sources: List[Dict], reason: str) -> str:
    lines = [
        f"⚠️ 大模型 API 调用失败，已自动降级为原文检索结果（原因：{reason}）。",
        "",
    ]
    for i, s in enumerate(sources, start=1):
        snippet = s["content"].strip().replace("\n", " ")
        if len(snippet) > 260:
            snippet = snippet[:260] + "..."
        lines.append(f"{i}. [{s['source_file']} | {s['chunk_id']}] (得分 {s['score']})")
        lines.append(f"   {snippet}")
    return "\n".join(lines)


def ask_with_fallback(question: str, sources: List[Dict]) -> Tuple[str, bool]:
    """调用 OpenAI 兼容大模型接口；任意异常时平稳降级返回原文片段，绝不报 500."""
    if not sources:
        return "语料中未找到足够依据，无法回答该问题。", False

    base_url = os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1").rstrip("/")
    api_key = os.getenv("LLM_API_KEY", "").strip()
    model = os.getenv("LLM_MODEL", "deepseek-chat").strip()
    timeout = float(os.getenv("LLM_TIMEOUT", "15"))

    if not api_key or api_key == "your_api_key_here":
        return _format_fallback(sources, "未配置有效 LLM_API_KEY"), True

    context = _build_context(sources)
    user_prompt = f"【参考片段】\n{context}\n\n【用户问题】\n{question}"

    try:
        with httpx.Client(timeout=timeout) as client:
            resp = client.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": model,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": user_prompt},
                    ],
                    "temperature": 0.2,
                },
            )
            resp.raise_for_status()
            data = resp.json()
            answer = data["choices"][0]["message"]["content"].strip()
            return answer, False
    except Exception as exc:
        return _format_fallback(sources, f"{type(exc).__name__}: {exc}"), True
