"""Запросы к Postgres: векторный и полнотекстовый поиск."""

from collections.abc import Sequence

import numpy as np
import psycopg

from lawrag.models import Chunk, RetrievedChunk

_COLUMNS = "chunk_id, doc_id, section_id, citation, text, metadata"

_VECTOR_SQL = f"""
SELECT {_COLUMNS}, 1 - (embedding <=> %(q)s) AS score
FROM chunks ORDER BY embedding <=> %(q)s LIMIT %(n)s
"""

# Слова запроса объединяются через ИЛИ: вопрос на естественном языке почти никогда
# не содержится в статье целиком. Чем больше слов совпало, тем выше ts_rank.
# Леммы уже получены конфигурацией языка, поэтому tsquery собирается через 'simple'.
_FULLTEXT_SQL = f"""
WITH q AS (
    SELECT to_tsquery('simple', string_agg(quote_literal(lexeme), ' | ')) AS tsq
    FROM unnest(to_tsvector(%(lang)s::regconfig, %(query)s))
)
SELECT {_COLUMNS}, ts_rank(tsv, q.tsq, 1) AS score
FROM chunks, q WHERE tsv @@ q.tsq
ORDER BY score DESC, chunk_id LIMIT %(n)s
"""


def _rows(rows: list[tuple], retriever: str) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(Chunk(*row[:6]), float(row[6]), rank, retriever)
        for rank, row in enumerate(rows, start=1)
    ]


def vector_search(
    conn: psycopg.Connection, query_vector: Sequence[float], n: int
) -> list[RetrievedChunk]:
    q = np.asarray(query_vector, dtype=np.float32)
    return _rows(conn.execute(_VECTOR_SQL, {"q": q, "n": n}).fetchall(), "vector")


def fulltext_search(
    conn: psycopg.Connection, query: str, n: int, language: str
) -> list[RetrievedChunk]:
    params = {"query": query, "n": n, "lang": language}
    return _rows(conn.execute(_FULLTEXT_SQL, params).fetchall(), "fulltext")
