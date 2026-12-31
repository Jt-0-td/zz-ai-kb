"""SQLite 存储与 FTS5/BM25 检索模块（核心函数 2：search_chunks）."""

import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Dict

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "kb.db"

_EN_NUM_RE = re.compile(r"[a-z0-9_+#.-]+", re.IGNORECASE)
_CN_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_for_fts(text: str) -> str:
    """将中英文混合文本转为适合 SQLite FTS5 的空格分词串。

    为什么要自己分词？
    SQLite 默认的 unicode61 分词器不切中文，直接搜“向量数据库”经常漏召回。
    这里对英文/数字保留完整词，对连续中文生成 2-gram（双字切片），
    零第三方依赖即可显著提升中文命中率。
    """
    lowered = text.lower()
    tokens: List[str] = _EN_NUM_RE.findall(lowered)

    for seq in _CN_SEQ_RE.findall(lowered):
        if len(seq) == 1:
            tokens.append(seq)
        else:
            for i in range(len(seq) - 1):
                tokens.append(seq[i : i + 2])

    return " ".join(tokens)


@contextmanager
def get_conn(db_path: Path = DEFAULT_DB_PATH) -> Iterator[sqlite3.Connection]:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    try:
        with conn:
            yield conn
    finally:
        # Windows 下 with sqlite3.connect() 只提交事务不关闭句柄，必须显式 close()
        conn.close()


def init_db(db_path: Path = DEFAULT_DB_PATH) -> None:
    """初始化三张业务表（documents / chunks / query_logs）和 FTS5 索引表."""
    with get_conn(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                source_file TEXT UNIQUE NOT NULL,
                char_count INTEGER NOT NULL,
                chunk_count INTEGER NOT NULL,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );

            CREATE TABLE IF NOT EXISTS chunks (
                chunk_id TEXT PRIMARY KEY,
                source_file TEXT NOT NULL,
                chunk_index INTEGER NOT NULL,
                content TEXT NOT NULL
            );

            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                chunk_id UNINDEXED,
                source_file UNINDEXED,
                tokens
            );

            CREATE TABLE IF NOT EXISTS query_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                question TEXT NOT NULL,
                degraded INTEGER NOT NULL DEFAULT 0,
                source_count INTEGER NOT NULL DEFAULT 0,
                latency_ms INTEGER NOT NULL DEFAULT 0,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            );
            """
        )


def upsert_document(
    source_file: str,
    char_count: int,
    chunks: List[Dict],
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    """幂等写入单个文档及其切片（重复导入同一文件名会先删旧切片再写新切片）."""
    init_db(db_path)
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO documents (source_file, char_count, chunk_count, updated_at)
            VALUES (?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(source_file) DO UPDATE SET
                char_count = excluded.char_count,
                chunk_count = excluded.chunk_count,
                updated_at = CURRENT_TIMESTAMP
            """,
            (source_file, char_count, len(chunks)),
        )
        conn.execute("DELETE FROM chunks WHERE source_file = ?", (source_file,))
        conn.execute("DELETE FROM chunks_fts WHERE source_file = ?", (source_file,))

        for ch in chunks:
            conn.execute(
                """
                INSERT INTO chunks (chunk_id, source_file, chunk_index, content)
                VALUES (?, ?, ?, ?)
                """,
                (ch["chunk_id"], ch["source_file"], ch["chunk_index"], ch["content"]),
            )
            conn.execute(
                """
                INSERT INTO chunks_fts (chunk_id, source_file, tokens)
                VALUES (?, ?, ?)
                """,
                (ch["chunk_id"], ch["source_file"], tokenize_for_fts(ch["content"])),
            )


def search_chunks(
    query: str,
    top_k: int = 4,
    db_path: Path = DEFAULT_DB_PATH,
) -> List[Dict]:
    """使用 SQLite FTS5 的 BM25 排序检索 Top-K 切片."""
    init_db(db_path)
    token_str = tokenize_for_fts(query)
    if not token_str:
        return []

    # 用去重后的 OR 查询，避免某一个虚词没出现就导致整条查空
    unique_tokens = list(dict.fromkeys(token_str.split()))
    match_expr = " OR ".join(f'"{t}"' for t in unique_tokens[:24])

    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT
                c.chunk_id,
                c.source_file,
                c.chunk_index,
                c.content,
                bm25(chunks_fts) AS score
            FROM chunks_fts
            JOIN chunks c ON c.chunk_id = chunks_fts.chunk_id
            WHERE chunks_fts MATCH ?
            ORDER BY score
            LIMIT ?
            """,
            (match_expr, top_k),
        ).fetchall()

    results: List[Dict] = []
    for r in rows:
        results.append(
            {
                "chunk_id": r["chunk_id"],
                "source_file": r["source_file"],
                "chunk_index": r["chunk_index"],
                "content": r["content"],
                # SQLite bm25() 越小越相关，转成正数方便直观展示
                "score": round(-float(r["score"]), 4),
            }
        )
    return results


def list_documents(db_path: Path = DEFAULT_DB_PATH) -> List[Dict]:
    init_db(db_path)
    with get_conn(db_path) as conn:
        rows = conn.execute(
            """
            SELECT source_file, char_count, chunk_count, updated_at
            FROM documents
            ORDER BY source_file
            """
        ).fetchall()
    return [dict(r) for r in rows]


def log_query(
    question: str,
    degraded: bool,
    source_count: int,
    latency_ms: int,
    db_path: Path = DEFAULT_DB_PATH,
) -> None:
    init_db(db_path)
    with get_conn(db_path) as conn:
        conn.execute(
            """
            INSERT INTO query_logs (question, degraded, source_count, latency_ms)
            VALUES (?, ?, ?, ?)
            """,
            (question, 1 if degraded else 0, source_count, latency_ms),
        )
