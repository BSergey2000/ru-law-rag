"""Пайплайн на LangGraph: переформулировка вопроса → поиск → ответ. Память — чекпойнтер.

Этими функциями пользуются и консольный чат, и FastAPI.
"""

import operator
from dataclasses import asdict, dataclass
from typing import Annotated, Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from lawrag import tracing
from lawrag.config import AppConfig, Settings
from lawrag.generation.answer import Answer, Citation, generate_answer
from lawrag.generation.llm import LLM
from lawrag.models import Chunk, RetrievedChunk
from lawrag.retrieval.base import Retriever
from lawrag.retrieval.log import chunk_records

HISTORY_MESSAGES = 6  # сколько последних реплик учитывать при переформулировке

REWRITE_PROMPT = """\
Ниже история диалога и новый вопрос пользователя. Перепиши новый вопрос так, чтобы он был
понятен без истории: подставь то, на что ссылаются местоимения и слова «а там», «этот срок»,
«такой документ» (название закона, предмет вопроса). Если вопрос уже самостоятельный, верни
его без изменений. Верни только текст вопроса, без пояснений и кавычек."""


class State(TypedDict, total=False):
    question: str
    standalone_question: str
    retrieved: list[dict[str, Any]]
    answer: dict[str, Any]
    history: Annotated[list[dict[str, str]], operator.add]


@dataclass(frozen=True)
class AskResult:
    thread_id: str
    question: str
    standalone_question: str
    answer: Answer
    chunks: list[dict[str, Any]]  # лог чанков: id, источник, оценка, позиция
    trace_id: str | None = None
    trace_url: str | None = None

    @property
    def text(self) -> str:
        return self.answer.render()


def _to_results(items: list[dict[str, Any]]) -> list[RetrievedChunk]:
    return [RetrievedChunk(**{**item, "chunk": Chunk(**item["chunk"])}) for item in items]


class Assistant:
    def __init__(self, retriever: Retriever, llm: LLM, checkpointer: Any = None) -> None:
        self.retriever = retriever
        self.llm = llm
        self._graph = self._build().compile(checkpointer=checkpointer or MemorySaver())

    # --- узлы графа ---
    def _rewrite(self, state: State) -> State:
        history = state.get("history", [])[-HISTORY_MESSAGES:]
        if not history:
            return {"standalone_question": state["question"]}
        dialog = "\n".join(
            f"{'Пользователь' if m['role'] == 'user' else 'Ассистент'}: {m['content']}"
            for m in history
        )
        reply = self.llm.chat(
            [
                {"role": "system", "content": REWRITE_PROMPT},
                {"role": "user", "content": f"{dialog}\n\nНовый вопрос: {state['question']}"},
            ],
            name="rewrite",
        )
        return {"standalone_question": reply.text.strip() or state["question"]}

    def _retrieve(self, state: State) -> State:
        query = state["standalone_question"]
        with tracing.observation("retrieve", as_type="retriever", input=query) as span:
            results = self.retriever.search(query)
            span.update(output=chunk_records(results), metadata={"retriever": self.retriever.name})
        return {"retrieved": [asdict(r) for r in results]}

    def _generate(self, state: State) -> State:
        answer = generate_answer(
            self.llm, state["standalone_question"], _to_results(state["retrieved"])
        )
        return {
            "answer": asdict(answer),
            "history": [
                {"role": "user", "content": state["question"]},
                {"role": "assistant", "content": answer.text},
            ],
        }

    def _build(self) -> StateGraph:
        graph = StateGraph(State)
        graph.add_node("rewrite", self._rewrite)
        graph.add_node("retrieve", self._retrieve)
        graph.add_node("generate", self._generate)
        graph.add_edge(START, "rewrite")
        graph.add_edge("rewrite", "retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph

    # --- вход ---
    def ask(self, question: str, thread_id: str) -> AskResult:
        config = {"configurable": {"thread_id": thread_id}}
        with tracing.root_observation(
            "ask", session_id=thread_id, input={"question": question}
        ) as root:
            state = self._graph.invoke({"question": question}, config)
            raw = state["answer"]
            answer = Answer(
                raw["text"], [Citation(**c) for c in raw["citations"]], raw["model"], raw["usage"]
            )
            trace_id, trace_url = tracing.current_trace()
            result = AskResult(
                thread_id=thread_id,
                question=question,
                standalone_question=state["standalone_question"],
                answer=answer,
                chunks=chunk_records(_to_results(state["retrieved"])),
                trace_id=trace_id,
                trace_url=trace_url,
            )
            root.update(
                output={"answer": result.text, "sources": [c.citation for c in answer.citations]}
            )
        return result

    def history(self, thread_id: str) -> list[dict[str, str]]:
        snapshot = self._graph.get_state({"configurable": {"thread_id": thread_id}})
        return snapshot.values.get("history", [])


def build_assistant(cfg: AppConfig, settings: Settings) -> Assistant:
    """Собирает ассистента с памятью в Postgres (та же база, что и индекс)."""
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    from lawrag.retrieval.retriever import PgRetriever

    pool = ConnectionPool(
        settings.database_url,
        max_size=4,
        kwargs={"autocommit": True, "row_factory": dict_row, "prepare_threshold": 0},
    )
    checkpointer = PostgresSaver(pool)
    checkpointer.setup()  # создаёт таблицы чекпойнтов, если их нет
    tracing.init_tracing(settings)
    llm = LLM(settings, cfg.generation)
    retriever: Retriever = PgRetriever(cfg, settings)
    if cfg.retrieval.decompose.enabled:
        from lawrag.retrieval.decompose import DecomposingRetriever

        retriever = DecomposingRetriever(retriever, llm, cfg.retrieval.decompose)
    return Assistant(retriever, llm, checkpointer)
