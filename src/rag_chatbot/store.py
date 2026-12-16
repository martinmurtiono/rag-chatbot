"""The index: SQLite (stdlib sqlite3) with the chunks, their embeddings and a keyword index.

    documents   one row per ingested file, with its content hash (unchanged files aren't embedded again)
    chunks      the passages answers are written from, each with its embedding (float32 BLOB)
    chunks_fts  FTS5 keyword index over the chunks (BM25), rowid = chunks.id
    meta        the embedding model the vectors came from (changing it re-embeds everything)

The corpus is one person's documents (a few hundred chunks at most), so vector search is a brute-force dot product
over a matrix kept in memory; no vector database is needed.
"""

import sqlite3
import threading
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class StoredChunk:
    id: int
    doc: str
    heading: str
    text: str


@dataclass(frozen=True)
class NewChunk:
    heading: str
    text: str
    embedding: np.ndarray


class Store:
    def __init__(self, path: Path | str):
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False, isolation_level=None)
        self._lock = threading.RLock()
        self._cache: tuple[list[StoredChunk], np.ndarray] | None = None
        self._db.executescript(
            """
            PRAGMA journal_mode = WAL;
            CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS documents (path TEXT PRIMARY KEY, hash TEXT NOT NULL, ingested_at TEXT NOT NULL);
            CREATE TABLE IF NOT EXISTS chunks (
              id INTEGER PRIMARY KEY,
              doc TEXT NOT NULL,
              heading TEXT NOT NULL,
              text TEXT NOT NULL,
              embedding BLOB NOT NULL
            );
            CREATE INDEX IF NOT EXISTS chunks_doc ON chunks(doc);
            CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(heading, text, tokenize = 'porter unicode61');
            """
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _write(self, fn) -> None:
        with self._lock:
            self._db.execute("BEGIN")
            try:
                fn()
                self._db.execute("COMMIT")
            except BaseException:
                self._db.execute("ROLLBACK")
                raise
            finally:
                self._cache = None

    def get_meta(self, key: str) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value FROM meta WHERE key = ?", (key,)).fetchone()
        return row[0] if row else None

    def set_meta(self, key: str, value: str) -> None:
        with self._lock:
            self._db.execute(
                "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                (key, value),
            )

    # ---- documents and chunks

    def document_hashes(self) -> dict[str, str]:
        with self._lock:
            return dict(self._db.execute("SELECT path, hash FROM documents").fetchall())

    def put_document(self, path: str, content_hash: str, chunks: list[NewChunk]) -> None:
        """Replaces a document's chunks (or adds the document)."""

        def write() -> None:
            self._delete_rows(path)
            now = datetime.now(UTC).isoformat()
            self._db.execute(
                "INSERT INTO documents (path, hash, ingested_at) VALUES (?, ?, ?)", (path, content_hash, now)
            )
            for c in chunks:
                blob = np.asarray(c.embedding, dtype=np.float32).tobytes()
                cur = self._db.execute(
                    "INSERT INTO chunks (doc, heading, text, embedding) VALUES (?, ?, ?, ?)",
                    (path, c.heading, c.text, blob),
                )
                self._db.execute(
                    "INSERT INTO chunks_fts (rowid, heading, text) VALUES (?, ?, ?)", (cur.lastrowid, c.heading, c.text)
                )

        self._write(write)

    def delete_document(self, path: str) -> None:
        self._write(lambda: self._delete_rows(path))

    def clear(self) -> None:
        """Every document and chunk (the embedding model changed: everything is embedded again)."""

        def write() -> None:
            for table in ("chunks_fts", "chunks", "documents"):
                self._db.execute(f"DELETE FROM {table}")

        self._write(write)

    def _delete_rows(self, path: str) -> None:
        self._db.execute("DELETE FROM chunks_fts WHERE rowid IN (SELECT id FROM chunks WHERE doc = ?)", (path,))
        self._db.execute("DELETE FROM chunks WHERE doc = ?", (path,))
        self._db.execute("DELETE FROM documents WHERE path = ?", (path,))

    def chunk_count(self) -> int:
        with self._lock:
            return self._db.execute("SELECT count(*) FROM chunks").fetchone()[0]

    def vectors(self) -> tuple[list[StoredChunk], np.ndarray]:
        """Every chunk and its embedding as rows of one matrix (cached until the index changes)."""
        with self._lock:
            if self._cache is None:
                rows = self._db.execute("SELECT id, doc, heading, text, embedding FROM chunks ORDER BY id").fetchall()
                chunks = [StoredChunk(r[0], r[1], r[2], r[3]) for r in rows]
                matrix = (
                    np.stack([np.frombuffer(r[4], dtype=np.float32) for r in rows])
                    if rows
                    else np.zeros((0, 0), dtype=np.float32)
                )
                self._cache = (chunks, matrix)
            return self._cache

    def keyword_search(self, match: str, limit: int) -> list[int]:
        """Chunk ids, best BM25 match first. `match` is an FTS5 query (see retrieve.keyword_query)."""
        if not match:
            return []
        with self._lock:
            rows = self._db.execute(
                "SELECT rowid FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?", (match, limit)
            ).fetchall()
        return [r[0] for r in rows]
