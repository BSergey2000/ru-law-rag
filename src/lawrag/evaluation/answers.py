"""Необязательная метрика: доля ответов LLM, в которых указан верный раздел (статья)."""

from collections.abc import Sequence
from dataclasses import dataclass

from lawrag.evaluation.dataset import Question
from lawrag.generation.answer import generate_answer
from lawrag.generation.llm import LLM
from lawrag.retrieval.base import Retriever


@dataclass(frozen=True)
class AnswerCheck:
    question: Question
    cited: list[tuple[str, str]]  # разделы, на которые сослался ответ
    correct: bool  # среди них есть эталонный


def answer_accuracy(
    retriever: Retriever, llm: LLM, questions: Sequence[Question], k: int
) -> tuple[float, list[AnswerCheck]]:
    checks: list[AnswerCheck] = []
    for q in questions:
        results = retriever.search(q.question, k)
        by_chunk = {r.chunk.chunk_id: (r.chunk.doc_id, r.chunk.section_id) for r in results}
        answer = generate_answer(llm, q.question, results)
        cited = list(dict.fromkeys(by_chunk[c.chunk_id] for c in answer.citations))
        checks.append(AnswerCheck(q, cited, bool(set(cited) & set(q.expected))))
    return sum(c.correct for c in checks) / len(checks), checks
