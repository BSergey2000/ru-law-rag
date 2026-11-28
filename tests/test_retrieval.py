import json
from pathlib import Path

import pytest

from lawrag.config import load_config, load_settings
from lawrag.models import Chunk, RetrievedChunk
from lawrag.retrieval.fusion import rrf
from lawrag.retrieval.log import log_retrieval

ROOT = Path(__file__).resolve().parents[1]


def _ranking(retriever: str, ids: list[str]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(Chunk(i, "D", i, f"D, {i}", "текст"), 1.0 / rank, rank, retriever)
        for rank, i in enumerate(ids, start=1)
    ]


def test_rrf_prefers_chunks_found_by_both_searches():
    fused = rrf(
        {
            "vector": _ranking("vector", ["a", "b", "c"]),
            "fulltext": _ranking("fulltext", ["b", "d"]),
        },
        rrf_k=60,
    )
    assert [r.chunk.chunk_id for r in fused] == ["b", "a", "d", "c"]
    assert [r.rank for r in fused] == [1, 2, 3, 4]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[0].details == {
        "vector_rank": 2,
        "vector_score": 0.5,
        "fulltext_rank": 1,
        "fulltext_score": 1.0,
    }


def test_rrf_single_ranking_keeps_order():
    fused = rrf({"vector": _ranking("vector", ["x", "y"])})
    assert [r.chunk.chunk_id for r in fused] == ["x", "y"]


def test_chunk_log_has_required_fields(tmp_path: Path):
    path = tmp_path / "logs" / "retrieval.jsonl"
    log_retrieval(path, "вопрос", "hybrid", _ranking("hybrid", ["a", "b"]))
    log_retrieval(path, "второй", "hybrid", [])
    first, second = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines())
    assert first["query"] == "вопрос" and first["retriever"] == "hybrid"
    assert first["chunks"][1] == {
        "rank": 2,
        "chunk_id": "b",
        "source": "D, b",
        "doc_id": "D",
        "section_id": "b",
        "score": 0.5,
    }
    assert second["chunks"] == []


# ---------- интеграционные: нужен Postgres с проиндексированными законами ----------


@pytest.fixture(scope="module")
def conn():
    from lawrag.index import store

    try:
        connection = store.connect(load_settings().database_url)
        indexed = connection.execute("SELECT count(*) FROM chunks").fetchone()[0]
    except Exception as exc:  # база не запущена или индекс не создан
        pytest.skip(f"нет базы с индексом: {exc}")
    if not indexed:
        pytest.skip("индекс пуст: выполните lawrag index")
    yield connection
    connection.close()


@pytest.mark.db
@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("согласие субъекта персональных данных на обработку", ("152-ФЗ", "9")),
        ("сроки хранения первичных учетных документов и регистров", ("402-ФЗ", "29")),
        ("статья 213.4 заявление гражданина о признании его банкротом", ("127-ФЗ", "213.4")),
    ],
)
def test_fulltext_search_finds_article(conn, query, expected):
    from lawrag.retrieval.pg import fulltext_search

    lang = load_config(ROOT / "config.yaml").retrieval.fts_language
    results = fulltext_search(conn, query, 5, lang)
    assert [r.rank for r in results] == [1, 2, 3, 4, 5]
    assert expected in {(r.chunk.doc_id, r.chunk.section_id) for r in results}
