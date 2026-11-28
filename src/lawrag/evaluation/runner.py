"""Стенд оценки поиска. Принимает любой объект с методом search(query, k) и датасет вопросов.

О корпусе и об устройстве поиска не знает: сторонний движок подключается обёрткой,
которая возвращает RetrievedChunk с заполненными doc_id и section_id.
"""

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, field

from lawrag.evaluation.dataset import Question
from lawrag.evaluation.metrics import mean_scores, score
from lawrag.retrieval.base import Retriever
from lawrag.retrieval.log import chunk_records


@dataclass(frozen=True)
class QuestionResult:
    question: Question
    chunks: list[dict]  # выдача: id чанка, источник, оценка, позиция
    scores: dict[str, float]


@dataclass(frozen=True)
class ConfigResult:
    name: str
    questions: list[QuestionResult]
    mean: dict[str, float]
    by_type: dict[str, dict[str, float]] = field(default_factory=dict)


def evaluate(
    retriever: Retriever, questions: Sequence[Question], k_values: Sequence[int], name: str = ""
) -> ConfigResult:
    max_k = max(k_values)
    results: list[QuestionResult] = []
    for q in questions:
        retrieved = retriever.search(q.question, max_k)
        sections = [(r.chunk.doc_id, r.chunk.section_id) for r in retrieved]
        results.append(
            QuestionResult(q, chunk_records(retrieved), score(sections, set(q.expected), k_values))
        )
    groups: dict[str, list[dict[str, float]]] = defaultdict(list)
    for r in results:
        groups[r.question.type].append(r.scores)
    return ConfigResult(
        name=name or retriever.name,
        questions=results,
        mean=mean_scores([r.scores for r in results]),
        by_type={t: mean_scores(rows) for t, rows in sorted(groups.items())},
    )


def _columns(k_values: Sequence[int]) -> list[str]:
    return [f"{m}@{k}" for m in ("hit", "recall", "mrr") for k in k_values]


def comparison_table(results: Sequence[ConfigResult], k_values: Sequence[int]) -> str:
    """Таблица сравнения конфигураций в Markdown."""
    cols = _columns(k_values)
    lines = [
        "| Конфигурация | " + " | ".join(cols) + " |",
        "|---|" + "---:|" * len(cols),
    ]
    for r in results:
        lines.append(f"| {r.name} | " + " | ".join(f"{r.mean[c]:.3f}" for c in cols) + " |")
    return "\n".join(lines)


def by_type_table(results: Sequence[ConfigResult], k_values: Sequence[int]) -> str:
    """Разбивка по типам вопросов: hit и MRR при наибольшем k."""
    k = max(k_values)
    types = sorted({t for r in results for t in r.by_type})
    counts = {t: sum(q.question.type == t for q in results[0].questions) for t in types}
    header = " | ".join(f"{t} (n={counts[t]})" for t in types)
    lines = [
        f"| Конфигурация, hit@{k} / mrr@{k} | {header} |",
        "|---|" + "---:|" * len(types),
    ]
    for r in results:
        cells = [f"{r.by_type[t][f'hit@{k}']:.2f} / {r.by_type[t][f'mrr@{k}']:.2f}" for t in types]
        lines.append(f"| {r.name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def misses(result: ConfigResult, k: int) -> list[QuestionResult]:
    """Вопросы, для которых среди первых k результатов нет ни одного эталонного раздела."""
    return [q for q in result.questions if q.scores[f"hit@{k}"] == 0.0]
