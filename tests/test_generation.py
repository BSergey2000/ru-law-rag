from lawrag.generation.answer import build_messages, parse_answer
from lawrag.generation.llm import LLMReply
from lawrag.models import Chunk, RetrievedChunk

RESULTS = [
    RetrievedChunk(
        Chunk(
            "402-ФЗ:29:1",
            "402-ФЗ",
            "29",
            "402-ФЗ, ст. 29",
            "402-ФЗ «О бухгалтерском учете»\nСтатья 29. Хранение документов\n"
            "1. Документы подлежат хранению не менее пяти лет после отчетного года.",
        ),
        0.9,
        1,
        "hybrid",
    ),
    RetrievedChunk(
        Chunk("402-ФЗ:9:1", "402-ФЗ", "9", "402-ФЗ, ст. 9", "Заголовок\nСтатья 9\nТекст статьи 9."),
        0.5,
        2,
        "hybrid",
    ),
]


def _reply(text: str) -> LLMReply:
    return LLMReply(text, "test-model", {"input": 1, "output": 1})


def test_prompt_contains_numbered_sources():
    user = build_messages("Сколько хранить?", RESULTS)[1]["content"]
    assert "[1] 402-ФЗ, ст. 29" in user and "[2] 402-ФЗ, ст. 9" in user
    assert user.endswith("Вопрос: Сколько хранить?")


def test_verbatim_quote_is_verified():
    raw = (
        '```json\n{"answer": "Не менее пяти лет [1].", "citations": [{"source": 1, '
        '"quote": "Документы подлежат  хранению не менее пяти лет"}]}\n```'
    )
    answer = parse_answer(_reply(raw), RESULTS)
    assert answer.text == "Не менее пяти лет [1]."
    (c,) = answer.citations
    assert (c.source, c.chunk_id, c.citation, c.verified) == (
        1,
        "402-ФЗ:29:1",
        "402-ФЗ, ст. 29",
        True,
    )
    assert "[1] 402-ФЗ, ст. 29: «Документы подлежат" in answer.render()


def test_invented_quote_is_replaced_by_chunk_text():
    raw = '{"answer": "Десять лет [1].", "citations": [{"source": 1, "quote": "хранить 10 лет"}]}'
    (c,) = parse_answer(_reply(raw), RESULTS).citations
    assert not c.verified
    assert c.quote.startswith("1. Документы подлежат хранению")


def test_plain_text_reply_still_gets_sources_from_markers():
    answer = parse_answer(_reply("Пять лет [1], см. также [2] и [7]."), RESULTS)
    assert [c.source for c in answer.citations] == [1, 2]  # [7] нет среди источников
    assert not any(c.verified for c in answer.citations)


def test_truncated_json_keeps_answer_text():
    raw = '{"answer": "Пять лет [1].", "citations": [{"source": 1, "quote": "Документы подл'
    answer = parse_answer(_reply(raw), RESULTS)
    assert answer.text == "Пять лет [1]."
    assert [c.source for c in answer.citations] == [1]


def test_unknown_source_number_is_ignored():
    raw = '{"answer": "Нет данных.", "citations": [{"source": 9, "quote": "что-то"}]}'
    assert parse_answer(_reply(raw), RESULTS).citations == []
