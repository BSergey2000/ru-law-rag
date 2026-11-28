from lawrag.config import DecomposeConfig
from lawrag.generation.llm import LLMReply
from lawrag.models import Chunk, RetrievedChunk
from lawrag.retrieval.decompose import DecomposingRetriever, interleave, parse_queries


def _results(prefix: str, ids: list[str]) -> list[RetrievedChunk]:
    return [
        RetrievedChunk(Chunk(i, "D", i, f"D, {i}", "текст"), 1.0, rank, prefix)
        for rank, i in enumerate(ids, start=1)
    ]


def test_parse_queries():
    assert parse_queries('```json\n{"queries": ["а", " б ", "а"]}\n```', "исходный", 3) == [
        "а",
        "б",
    ]
    assert parse_queries('{"queries": ["1", "2", "3", "4"]}', "исходный", 3) == ["1", "2", "3"]
    assert parse_queries("не JSON", "исходный", 3) == ["исходный"]
    assert parse_queries('{"queries": []}', "исходный", 3) == ["исходный"]
    assert parse_queries('{"queries": "строка"}', "исходный", 3) == ["исходный"]


def test_interleave_alternates_and_deduplicates():
    merged = interleave(
        [("q1", _results("x", ["a", "b", "c"])), ("q2", _results("x", ["b", "d", "e"]))], limit=4
    )
    assert [r.chunk.chunk_id for r in merged] == ["a", "b", "d", "c"]
    assert [r.rank for r in merged] == [1, 2, 3, 4]
    assert merged[2].details == {"query": "q2", "query_rank": 2}


class _Base:
    name = "base"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        self.queries.append(query)
        return _results("base", [f"{query}-1", f"{query}-2"])


class _LLM:
    def __init__(self, reply: str) -> None:
        self.reply = reply

    def chat(self, messages, **_) -> LLMReply:
        return LLMReply(self.reply, "fake", {})


def test_simple_question_is_searched_once_unchanged():
    base = _Base()
    retriever = DecomposingRetriever(base, _LLM('{"queries": ["вопрос"]}'), DecomposeConfig())
    results = retriever.search("вопрос", 5)
    assert base.queries == ["вопрос"]
    assert [r.chunk.chunk_id for r in results] == ["вопрос-1", "вопрос-2"]
    assert retriever.name == "base+decompose"


def test_compound_question_searches_each_part():
    base = _Base()
    llm = _LLM('{"queries": ["суд", "мфц"]}')
    results = DecomposingRetriever(base, llm, DecomposeConfig(max_chunks=3)).search("суд и мфц", 2)
    assert base.queries == ["суд", "мфц"]
    assert [r.chunk.chunk_id for r in results] == ["суд-1", "мфц-1", "суд-2"]


def test_broken_llm_reply_falls_back_to_original_question():
    base = _Base()
    DecomposingRetriever(base, _LLM("ошибка"), DecomposeConfig()).search("вопрос", 5)
    assert base.queries == ["вопрос"]
