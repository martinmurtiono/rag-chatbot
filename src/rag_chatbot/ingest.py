"""Ingestion: the knowledge folder → text → chunks → embeddings → the index."""

import hashlib
import logging
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

from .chunking import CHUNKER_VERSION, chunk_text, passage_text
from .models import Embedder
from .store import NewChunk, Store

log = logging.getLogger("rag_chatbot.ingest")

TYPES = {".pdf", ".md", ".markdown", ".txt"}


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    unchanged: int = 0
    failed: list[str] = field(default_factory=list)
    chunks: int = 0


def extract_text(path: str, data: bytes) -> str:
    """The text of a document. PDFs (resumes usually are) go through pypdf."""
    if Path(path).suffix.lower() != ".pdf":
        return data.decode("utf-8", errors="replace")
    from pypdf import PdfReader

    return "\n\n".join(page.extract_text() or "" for page in PdfReader(BytesIO(data)).pages)


def list_files(directory: Path) -> list[str]:
    if not directory.is_dir():
        return []
    return sorted(
        str(p.relative_to(directory))
        for p in directory.rglob("*")
        if p.is_file()
        and p.suffix.lower() in TYPES
        and not p.name.startswith(".")
        and p.name.lower() != "readme.md"  # the folder's own instructions, not about the subject
    )


def snapshot(directory: Path) -> dict[str, tuple[int, int]]:
    """(mtime, size) of every document: cheap to compare, to notice changes without hashing."""
    out = {}
    for name in list_files(directory):
        st = (directory / name).stat()
        out[name] = (st.st_mtime_ns, st.st_size)
    return out


def ingest(
    store: Store, embedder: Embedder, directory: Path, max_chars: int = 1200, overlap_chars: int = 180
) -> IngestReport:
    """Brings the index up to date with the folder: new and changed files are parsed, chunked, embedded and stored;
    deleted files are dropped; unchanged files (same content hash) are left alone. If the embedding model or the way
    documents are cut into chunks changed, everything is indexed again (vectors from different models can't be
    compared; old chunks would keep the old cuts)."""
    report = IngestReport()
    index = f"{embedder.model} chunker={CHUNKER_VERSION} max={max_chars} overlap={overlap_chars}"
    if store.get_meta("index") != index:
        store.clear()
        store.set_meta("index", index)

    known = store.document_hashes()
    files = list_files(directory)
    for name in files:
        try:
            data = (directory / name).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            previous = known.get(name)
            if previous == digest:
                report.unchanged += 1
                continue
            chunks = chunk_text(extract_text(name, data), max_chars, overlap_chars)
            vectors = embedder.embed_passages([passage_text(c.heading, c.text) for c in chunks]) if chunks else []
            store.put_document(
                name, digest, [NewChunk(c.heading, c.text, v) for c, v in zip(chunks, vectors, strict=True)]
            )
            (report.updated if previous else report.added).append(name)
            log.info("ingested %s: %d chunks", name, len(chunks))
        except Exception as err:  # one bad file shouldn't stop the rest
            report.failed.append(name)
            log.warning("could not ingest %s: %s", name, err)
    for name in known:
        if name not in files:
            store.delete_document(name)
            report.removed.append(name)
            log.info("removed %s", name)
    report.chunks = store.chunk_count()
    return report
