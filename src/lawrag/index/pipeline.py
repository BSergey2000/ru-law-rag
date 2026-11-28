"""Индексация: документы → чанки → эмбеддинги → база. О виде корпуса не знает."""

from collections.abc import Callable, Iterable
from dataclasses import dataclass

from lawrag.config import AppConfig, Settings
from lawrag.index import store
from lawrag.index.embedder import Embedder
from lawrag.models import Chunk, Document

Chunker = Callable[[Document, int], list[Chunk]]


@dataclass(frozen=True)
class IndexReport:
    doc_id: str
    title: str
    sections: int
    chunks: int


def build_index(
    documents: Iterable[Document],
    chunker: Chunker,
    cfg: AppConfig,
    settings: Settings,
    embedder: Embedder | None = None,
    show_progress: bool = False,
) -> list[IndexReport]:
    embedder = embedder or Embedder(cfg.embeddings)
    reports: list[IndexReport] = []
    with store.connect(settings.database_url) as conn:
        store.ensure_schema(conn, embedder.dimension, cfg.retrieval.fts_language)
        for doc in documents:
            chunks = chunker(doc, cfg.chunking.max_chars)
            vectors = embedder.embed([c.text for c in chunks], show_progress=show_progress)
            store.replace_document(conn, doc.doc_id, chunks, vectors)
            reports.append(
                IndexReport(doc.doc_id, doc.title, len({c.section_id for c in chunks}), len(chunks))
            )
    return reports
