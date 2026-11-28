"""Хранилище чанков в Postgres: векторы (pgvector) и полнотекстовый индекс в одной таблице."""

import re
from collections.abc import Sequence

import psycopg
from pgvector.psycopg import register_vector
from psycopg.types.json import Jsonb

from lawrag.models import Chunk

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id   text PRIMARY KEY,
    doc_id     text NOT NULL,
    section_id text NOT NULL,
    citation   text NOT NULL,
    text       text NOT NULL,
    metadata   jsonb NOT NULL DEFAULT '{{}}',
    embedding  vector({dim}) NOT NULL,
    tsv        tsvector GENERATED ALWAYS AS (to_tsvector('{lang}', text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_embedding_idx ON chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS chunks_doc_idx ON chunks (doc_id);
"""


def connect(database_url: str) -> psycopg.Connection:
    if not database_url:
        raise RuntimeError("DATABASE_URL не задан (см. .env.example)")
    conn = psycopg.connect(database_url)
    conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
    conn.commit()
    register_vector(conn)
    return conn


def ensure_schema(conn: psycopg.Connection, dim: int, fts_language: str) -> None:
    if not re.fullmatch(r"[a-z_]+", fts_language):
        raise ValueError(f"Недопустимое имя конфигурации FTS: {fts_language!r}")
    conn.execute(_SCHEMA.format(dim=int(dim), lang=fts_language))
    conn.commit()


def replace_document(
    conn: psycopg.Connection,
    doc_id: str,
    chunks: Sequence[Chunk],
    embeddings: Sequence[Sequence[float]],
) -> None:
    """Перезаписывает все чанки документа: повторная индексация не плодит дубликаты."""
    import numpy as np

    with conn.cursor() as cur:
        cur.execute("DELETE FROM chunks WHERE doc_id = %s", (doc_id,))
        cur.executemany(
            "INSERT INTO chunks (chunk_id, doc_id, section_id, citation, text, metadata, embedding)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s)",
            [
                (
                    c.chunk_id,
                    c.doc_id,
                    c.section_id,
                    c.citation,
                    c.text,
                    Jsonb(c.metadata),
                    np.asarray(e, dtype=np.float32),
                )
                for c, e in zip(chunks, embeddings, strict=True)
            ],
        )
    conn.commit()
