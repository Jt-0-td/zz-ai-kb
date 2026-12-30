"""文档解析与切片模块（核心函数 1：chunk_text）."""

from pathlib import Path
from typing import List, Dict


def read_text_file(file_path: Path) -> str:
    """读取 .md / .txt 文件内容（UTF-8，兼容带 BOM 文件）."""
    return file_path.read_text(encoding="utf-8-sig").strip()


def chunk_text(
    text: str,
    source_file: str,
    chunk_size: int = 400,
    overlap: int = 50,
) -> List[Dict]:
    """按固定窗口 + 重叠长度切分文本，保留来源文件名与切片编号。

    为什么要有 overlap（重叠）？
    防止一条关键信息（比如“岗位职责”里的某句话）刚好被切在两段边界上，
    导致检索时上下文断裂。
    """
    cleaned = text.strip()
    if not cleaned:
        return []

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
