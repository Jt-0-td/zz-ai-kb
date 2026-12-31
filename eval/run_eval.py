"""自动化评测脚本（冲刺块 3 核心）：统计检索命中率、关键词命中率与库外拒答准确率."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.chunker import chunk_text, read_text_file
from app.db import search_chunks, upsert_document
from app.llm import ask_with_fallback

REFUSAL_MARKERS = ("未找到足够依据", "无法回答", "未提及", "没有相关信息", "未包含")


def rebuild_index(
    raw_dir: Path,
    db_path: Path,
    chunk_size: int,
    overlap: int,
    mode: str,
) -> tuple[int, int]:
    """重建临时评测索引，并返回 (切片总数, 被硬截断的切片数)."""
    if db_path.exists():
        db_path.unlink()
    total_chunks = 0
    truncated = 0
    for fp in sorted(raw_dir.glob("*.md")):
        text = read_text_file(fp)
        chunks = chunk_text(
            text,
            source_file=fp.name,
            chunk_size=chunk_size,
            overlap=overlap,
            mode=mode,
        )
        for ch in chunks[:-1]:
            # 真实断句检测：非最后一片的结尾，若在原文里紧接的不是换行符，说明把同一行/词拦腰截断了
            tail = ch["content"].rstrip()
            pos = text.find(tail)
            if pos != -1:
                after_idx = pos + len(tail)
                if after_idx < len(text) and text[after_idx] != "\n":
                    truncated += 1
        upsert_document(fp.name, len(text), chunks, db_path=db_path)
        total_chunks += len(chunks)
    return total_chunks, truncated


def is_refusal(answer: str) -> bool:
    return any(m in answer for m in REFUSAL_MARKERS)


def main() -> None:
    parser = argparse.ArgumentParser(description="评测郑州 AI/Python 实习知识库")
    parser.add_argument("--top-k", type=int, default=4)
    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=50)
    parser.add_argument("--mode", choices=["fixed", "section"], default="section")
    parser.add_argument("--retrieval-only", action="store_true", help="只测检索命中率（不调 LLM）")
    parser.add_argument("--out", type=str, default="", help="可选：保存 JSON 结果路径")
    args = parser.parse_args()

    eval_db = ROOT / "data" / "eval_tmp.db"
    raw_dir = ROOT / "data" / "raw"
    questions = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))

    total_chunks, truncated_chunks = rebuild_index(
        raw_dir, eval_db, args.chunk_size, args.overlap, args.mode
    )

    in_scope_total = 0
    retrieval_hits = 0
    answer_hits = 0
    out_scope_total = 0
    refusal_hits = 0
    details = []

    for q in questions:
        sources = search_chunks(q["question"], top_k=args.top_k, db_path=eval_db)
        retrieved_files = [s["source_file"] for s in sources]

        item = {
            "id": q["id"],
            "type": q["type"],
            "question": q["question"],
            "retrieved_files": retrieved_files,
        }

        if q["type"] == "in_scope":
            in_scope_total += 1
            hit = any(f in retrieved_files for f in q["expected_files"])
            if hit:
                retrieval_hits += 1
            item["retrieval_hit"] = hit

            if not args.retrieval_only:
                answer, degraded = ask_with_fallback(q["question"], sources)
                kw_ok = all(kw.lower() in answer.lower() for kw in q["expected_keywords"])
                if kw_ok:
                    answer_hits += 1
                item["answer_ok"] = kw_ok
                item["degraded"] = degraded
                item["answer_preview"] = answer[:120].replace("\n", " ")
        else:
            out_scope_total += 1
            if not args.retrieval_only:
                answer, degraded = ask_with_fallback(q["question"], sources)
                refused = is_refusal(answer)
                if refused:
                    refusal_hits += 1
                item["refused"] = refused
                item["degraded"] = degraded
                item["answer_preview"] = answer[:120].replace("\n", " ")

        details.append(item)

    if eval_db.exists():
        eval_db.unlink()

    summary = {
        "mode": args.mode,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "top_k": args.top_k,
        "total_chunks": total_chunks,
        "truncated_chunks": truncated_chunks,
        "retrieval_hit_rate": f"{retrieval_hits}/{in_scope_total} ({retrieval_hits / in_scope_total:.0%})",
    }
    if not args.retrieval_only:
        summary["answer_kw_rate"] = f"{answer_hits}/{in_scope_total} ({answer_hits / in_scope_total:.0%})"
        summary["refusal_rate"] = f"{refusal_hits}/{out_scope_total} ({refusal_hits / out_scope_total:.0%})"

    print("=== 评测汇总 ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")

    print("\n=== 未通过项 ===")
    any_fail = False
    for d in details:
        if d["type"] == "in_scope" and (not d.get("retrieval_hit") or d.get("answer_ok") is False):
            any_fail = True
            print(f"  [{d['id']}] {d['question']} | retrieval={d.get('retrieval_hit')} | answer_ok={d.get('answer_ok')} | got={d['retrieved_files'][:2]}")
        if d["type"] == "out_of_scope" and d.get("refused") is False:
            any_fail = True
            print(f"  [{d['id']}] (应拒答) {d['question']} | preview={d.get('answer_preview')}")
    if not any_fail:
        print("  无")

    if args.out:
        out_path = ROOT / args.out
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"summary": summary, "details": details}, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
