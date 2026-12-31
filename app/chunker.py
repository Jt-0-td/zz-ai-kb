"""文档解析与切片模块（核心函数 1：chunk_text & chunk_by_section）."""

import re
from pathlib import Path
from typing import Dict, List

_SECTION_SPLIT_RE = re.compile(r"\n(?=#{1,3}\s)")


def read_text_file(file_path: Path) -> str:
    """读取 .md / .txt 文件内容（UTF-8，兼容带 BOM 文件）."""
    return file_path.read_text(encoding="utf-8-sig").strip()


def chunk_text(
    text: str,
    source_file: str,
    chunk_size: int = 400,
    overlap: int = 50,
    mode: str = "section",
) -> List[Dict]:
    """将文档切分为带来源与编号的切片。

    支持两种策略，方便做基线 vs 调优对比实验：
    - mode="fixed"  ：固定窗口硬切（可能把“1. 计算机”拦腰截断）
    - mode="section"：优先按 Markdown 标题（# / ## / ###）与换行边界切（不断词、不断句）
    """
    cleaned = text.strip()
    if not cleaned:
        return []

    if mode == "fixed":
        return _chunk_fixed(cleaned, source_file, chunk_size, overlap)
    if mode == "section":
        return _chunk_by_section(cleaned, source_file, max_chunk_size=chunk_size)
    raise ValueError(f"不支持的切片策略: {mode}")


def _chunk_fixed(
    cleaned: str,
    source_file: str,
    chunk_size: int = 400,
    overlap: int = 50,
) -> List[Dict]:
    if overlap >= chunk_size:
        raise ValueError("overlap 必须小于 chunk_size")

    step = chunk_size - overlap
    chunks: List[Dict] = []
    idx = 0

    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if not piece:
            continue
        chunks.append(
            {
                "chunk_id": f"{source_file}#c{idx}",
                "source_file": source_file,
                "chunk_index": idx,
                "content": piece,
            }
        )
        idx += 1
        if start + chunk_size >= len(cleaned):
            break

    return chunks


def _chunk_by_section(
    cleaned: str,
    source_file: str,
    max_chunk_size: int = 500,
) -> List[Dict]:
    """按 Markdown 标题分节；超长节再按行合并，尽量保证完整句子不被切开."""
    sections = [s.strip() for s in _SECTION_SPLIT_RE.split(cleaned) if s.strip()]
    pieces: List[str] = []

    for sec in sections:
        if len(sec) <= max_chunk_size:
            pieces.append(sec)
            continue

        # 超过上限时按行切分合并，避免拦腰截断词句
        lines = sec.splitlines()
        buf = ""
        for line in lines:
            candidate = f"{buf}\n{line}".strip() if buf else line
            if len(candidate) <= max_chunk_size:
                buf = candidate
            else:
                if buf:
                    pieces.append(buf)
                buf = line
        if buf:
            pieces.append(buf)

    # 若第一个节（如标题+元信息）很短，保持独立或按原样输出，带清晰语义边界
    chunks: List[Dict] = []
    for idx, piece in enumerate(pieces):
        chunks.append(
            {
                "chunk_id": f"{source_file}#c{idx}",
                "source_file": source_file,
                "chunk_index": idx,
                "content": piece,
            }
        )
    return chunks
