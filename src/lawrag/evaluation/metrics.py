"""Метрики извлечения: hit@k, recall@k, MRR@k.

Считаются по разделам документов (для законов — по статьям): выдача из k чанков
сводится к упорядоченному списку разделов, эталон — множество разделов.
"""

from collections.abc import Sequence

Section = tuple[str, str]  # (doc_id, section_id)


def hit_at_k(retrieved: Sequence[Section], expected: set[Section], k: int) -> float:
    """1, если среди первых k результатов есть хотя бы один эталонный раздел."""
    return float(any(s in expected for s in retrieved[:k]))


def recall_at_k(retrieved: Sequence[Section], expected: set[Section], k: int) -> float:
    """Доля эталонных разделов, найденных среди первых k результатов."""
    return len(expected & set(retrieved[:k])) / len(expected) if expected else 0.0


def mrr_at_k(retrieved: Sequence[Section], expected: set[Section], k: int) -> float:
    """1 / позиция первого эталонного раздела среди первых k результатов; 0, если его нет."""
    for rank, section in enumerate(retrieved[:k], start=1):
        if section in expected:
            return 1.0 / rank
    return 0.0


METRICS = {"hit": hit_at_k, "recall": recall_at_k, "mrr": mrr_at_k}


def score(retrieved: Sequence[Section], expected: set[Section], k_values: Sequence[int]) -> dict:
    """{'hit@1': …, 'recall@1': …, 'mrr@1': …, 'hit@3': …}"""
    return {
        f"{name}@{k}": fn(retrieved, expected, k) for k in k_values for name, fn in METRICS.items()
    }


def mean_scores(rows: Sequence[dict[str, float]]) -> dict[str, float]:
    if not rows:
        return {}
    return {key: sum(r[key] for r in rows) / len(rows) for key in rows[0]}
