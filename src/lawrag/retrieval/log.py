"""Лог чанков: для каждого запроса — id чанка, источник, оценка релевантности, позиция."""

import json
import uuid
from datetime import UTC, datetime
from pathlib import Path

from lawrag.models import RetrievedChunk


def chunk_records(results: list[RetrievedChunk]) -> list[dict]:
    return [
        {
            "rank": r.rank,
            "chunk_id": r.chunk.chunk_id,
            "source": r.chunk.citation,
            "doc_id": r.chunk.doc_id,
            "section_id": r.chunk.section_id,
            "score": round(r.score, 6),
            **r.details,
        }
        for r in results
    ]


def log_retrieval(path: Path, query: str, retriever: str, results: list[RetrievedChunk]) -> dict:
    """Дописывает одну JSON-строку на запрос и возвращает записанную запись."""
    record = {
        "ts": datetime.now(UTC).isoformat(timespec="seconds"),
        "request_id": uuid.uuid4().hex[:12],
        "query": query,
        "retriever": retriever,
        "chunks": chunk_records(results),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")
    return record
