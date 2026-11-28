from lawrag.generation.llm import LLMReply
from lawrag.graph import Assistant
from lawrag.models import Chunk, RetrievedChunk


class FakeRetriever:
    name = "fake"

    def __init__(self) -> None:
        self.queries: list[str] = []

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        self.queries.append(query)
        chunk = Chunk("D:1:1", "D", "1", "D, ст. 1", "Закон\nСтатья 1\nСрок составляет 30 дней.")
        return [RetrievedChunk(chunk, 0.9, 1, "fake")]


class FakeLLM:
    model = "fake"

    def __init__(self) -> None:
        self.calls: list[list[dict[str, str]]] = []

    def chat(self, messages, **_) -> LLMReply:
        self.calls.append(messages)
        if "Новый вопрос:" in messages[-1]["content"]:
            return LLMReply("Какой срок по закону D для юридических лиц?", "fake", {})
        return LLMReply(
            '{"answer": "30 дней [1].", "citations": [{"source": 1, "quote": "30 дней"}]}',
            "fake",
            {},
        )


def test_first_question_is_not_rewritten_and_answer_has_citation():
    retriever, llm = FakeRetriever(), FakeLLM()
    result = Assistant(retriever, llm).ask("Какой срок?", "t1")
    assert retriever.queries == ["Какой срок?"]
    assert len(llm.calls) == 1  # только генерация
    assert result.answer.citations[0].verified
    assert "[1] D, ст. 1: «30 дней»" in result.text
    assert result.chunks[0]["chunk_id"] == "D:1:1" and result.chunks[0]["rank"] == 1


def test_follow_up_uses_history_of_the_same_thread():
    retriever, llm = FakeRetriever(), FakeLLM()
    assistant = Assistant(retriever, llm)
    assistant.ask("Какой срок?", "t1")
    second = assistant.ask("А для юридических лиц?", "t1")
    assert second.standalone_question == "Какой срок по закону D для юридических лиц?"
    assert retriever.queries[-1] == second.standalone_question  # ищем по переписанному вопросу
    rewrite_prompt = llm.calls[1][-1]["content"]
    assert "Пользователь: Какой срок?" in rewrite_prompt and "30 дней [1]." in rewrite_prompt
    assert [m["role"] for m in assistant.history("t1")] == ["user", "assistant"] * 2


def test_threads_are_isolated():
    retriever, llm = FakeRetriever(), FakeLLM()
    assistant = Assistant(retriever, llm)
    assistant.ask("Какой срок?", "t1")
    other = assistant.ask("А для юридических лиц?", "t2")
    assert other.standalone_question == "А для юридических лиц?"
    assert len(assistant.history("t2")) == 2
