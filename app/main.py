"""FastAPI 主入口 + 单文件极简演示页面（一条命令启动）."""

import time
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from app.chunker import chunk_text, read_text_file
from app.db import init_db, list_documents, log_query, search_chunks, upsert_document
from app.llm import ask_with_fallback

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

app = FastAPI(title="郑州 AI/Python 实习知识库 (MVP)", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1, description="要提问的问题")
    top_k: int = Field(4, ge=1, le=10, description="检索片段数量")


class IngestRequest(BaseModel):
    chunk_size: int = Field(500, ge=100, le=2000)
    overlap: int = Field(50, ge=0, le=400)
    mode: str = Field("section", pattern="^(fixed|section)$")


@app.on_event("startup")
def on_startup() -> None:
    init_db()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/documents")
def get_documents() -> dict:
    docs = list_documents()
    return {"count": len(docs), "documents": docs}


@app.post("/ingest")
def ingest_raw_dir(req: Optional[IngestRequest] = None) -> dict:
    """批量导入 data/raw/ 下所有 .md / .txt 文件."""
    if not RAW_DIR.exists():
        raise HTTPException(status_code=404, detail=f"目录不存在：{RAW_DIR}")

    params = req or IngestRequest()
    files = sorted(
        p for p in RAW_DIR.iterdir() if p.is_file() and p.suffix.lower() in {".md", ".txt"}
    )
    total_chunks = 0
    for fp in files:
        text = read_text_file(fp)
        chunks = chunk_text(
            text,
            source_file=fp.name,
            chunk_size=params.chunk_size,
            overlap=params.overlap,
            mode=params.mode,
        )
        upsert_document(fp.name, len(text), chunks)
        total_chunks += len(chunks)

    return {"ingested_files": len(files), "total_chunks": total_chunks}


@app.post("/upload")
async def upload_file(file: UploadFile = File(...)) -> dict:
    """上传单个 .md / .txt 文档并切片入库."""
    filename = Path(file.filename or "uploaded.txt").name
    if Path(filename).suffix.lower() not in {".md", ".txt"}:
        raise HTTPException(status_code=400, detail="目前仅支持 .md 或 .txt 文件")

    content_bytes = await file.read()
    text = content_bytes.decode("utf-8-sig", errors="replace").strip()
    if not text:
        raise HTTPException(status_code=400, detail="文件内容为空")

    chunks = chunk_text(text, source_file=filename, chunk_size=400, overlap=50)
    upsert_document(filename, len(text), chunks)
    return {"source_file": filename, "char_count": len(text), "chunk_count": len(chunks)}


@app.post("/ask")
def ask(req: AskRequest) -> dict:
    """检索 Top-K 切片并调用大模型生成带出处回答（API 异常自动降级）."""
    t0 = time.perf_counter()
    sources = search_chunks(req.question, top_k=req.top_k)
    answer, degraded = ask_with_fallback(req.question, sources)
    latency_ms = int((time.perf_counter() - t0) * 1000)

    log_query(req.question, degraded=degraded, source_count=len(sources), latency_ms=latency_ms)
    return {
        "question": req.question,
        "answer": answer,
        "degraded": degraded,
        "latency_ms": latency_ms,
        "sources": sources,
    }


DEMO_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width,initial-scale=1" />
  <title>郑州 AI/Python 实习知识库 (MVP)</title>
  <style>
    body { font-family: system-ui, -apple-system, sans-serif; max-width: 820px; margin: 32px auto; padding: 0 16px; line-height: 1.6; color: #1f2937; }
    h1 { font-size: 1.4rem; margin-bottom: 4px; }
    .sub { color: #6b7280; font-size: 0.9rem; margin-bottom: 20px; }
    .row { display: flex; gap: 8px; margin-bottom: 12px; flex-wrap: wrap; }
    input[type="text"] { flex: 1; min-width: 240px; padding: 10px 12px; border: 1px solid #d1d5db; border-radius: 6px; font-size: 1rem; }
    button { padding: 10px 16px; border: none; border-radius: 6px; background: #2563eb; color: #fff; cursor: pointer; font-size: 0.95rem; }
    button.secondary { background: #374151; }
    button:disabled { opacity: 0.6; }
    .card { background: #f9fafb; border: 1px solid #e5e7eb; border-radius: 8px; padding: 14px 16px; margin-top: 14px; white-space: pre-wrap; }
    .badge { display: inline-block; font-size: 0.78rem; padding: 2px 8px; border-radius: 99px; margin-bottom: 8px; background: #dcfce7; color: #166534; }
    .badge.warn { background: #fef3c7; color: #92400e; }
    .src { font-size: 0.88rem; color: #374151; border-top: 1px dashed #d1d5db; margin-top: 10px; padding-top: 8px; }
    a { color: #2563eb; }
  </style>
</head>
<body>
  <h1>郑州 AI / Python 实习知识库 (MVP)</h1>
  <div class="sub">SQLite FTS5 中文 bigram 检索 · 强溯源防幻觉 · API 异常降级 · <a href="/docs" target="_blank">FastAPI /docs</a></div>

  <div class="row">
    <button class="secondary" onclick="ingestAll()">导入 data/raw/ 全部 JD</button>
    <input type="file" id="fileInput" accept=".md,.txt" />
    <button class="secondary" onclick="uploadOne()">上传单个文档</button>
    <span id="status" style="align-self:center;color:#4b5563;font-size:0.9rem;"></span>
  </div>

  <div class="row">
    <input type="text" id="q" placeholder="例如：哪些郑州实习岗明确提到 RAG 或向量数据库？" />
    <button id="askBtn" onclick="ask()">提问</button>
  </div>

  <div id="result"></div>

  <script>
    async function refreshStatus() {
      const r = await fetch('/documents');
      const d = await r.json();
      document.getElementById('status').textContent = `当前已入库 ${d.count} 份文档`;
    }
    async function ingestAll() {
      document.getElementById('status').textContent = '导入中...';
      const r = await fetch('/ingest', { method: 'POST' });
      const d = await r.json();
      document.getElementById('status').textContent = `已导入 ${d.ingested_files} 份，共 ${d.total_chunks} 个切片`;
    }
    async function uploadOne() {
      const f = document.getElementById('fileInput').files[0];
      if (!f) { alert('先选择一个 .md 或 .txt 文件'); return; }
      const fd = new FormData(); fd.append('file', f);
      const r = await fetch('/upload', { method: 'POST', body: fd });
      const d = await r.json();
      if (!r.ok) { alert(d.detail || '上传失败'); return; }
      document.getElementById('status').textContent = `已上传 ${d.source_file}（${d.chunk_count} 个切片）`;
    }
    async function ask() {
      const q = document.getElementById('q').value.trim();
      if (!q) return;
      const btn = document.getElementById('askBtn');
      btn.disabled = true; btn.textContent = '检索中...';
      try {
        const r = await fetch('/ask', {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ question: q, top_k: 4 })
        });
        const d = await r.json();
        const badge = d.degraded
          ? `<span class="badge warn">已降级返回原文 · ${d.latency_ms}ms</span>`
          : `<span class="badge">LLM 正常作答 · ${d.latency_ms}ms</span>`;
        const srcs = (d.sources || []).map(s =>
          `<div class="src"><b>[${s.source_file} | ${s.chunk_id}]</b> (得分 ${s.score})<br/>${escapeHtml(s.content)}</div>`
        ).join('');
        document.getElementById('result').innerHTML =
          `<div class="card">${badge}<div>${escapeHtml(d.answer)}</div>${srcs}</div>`;
      } finally {
        btn.disabled = false; btn.textContent = '提问';
      }
    }
    function escapeHtml(s) {
      return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
    }
    document.getElementById('q').addEventListener('keydown', e => { if (e.key === 'Enter') ask(); });
    refreshStatus();
  </script>
</body>
</html>"""


@app.get("/", response_class=HTMLResponse)
def index() -> str:
    return DEMO_HTML
