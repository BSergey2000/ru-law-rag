"""Датасет вопросов для оценки поиска (JSONL). Формат не зависит от корпуса.

Строка: {"id", "question", "type", "expected": [{"doc_id", "section_id"}, …], "evidence"?}
``evidence`` — необязательные фразы, которые должны дословно встречаться в эталонных
разделах (по одной на раздел); по ним проверяется корректность самой разметки.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path

Section = tuple[str, str]  # (doc_id, section_id)


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    type: str
    expected: tuple[Section, ...]
    evidence: tuple[str, ...] = field(default=())


def load_dataset(path: Path) -> list[Question]:
    questions = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        questions.append(
            Question(
                id=row["id"],
                question=row["question"],
                type=row.get("type", ""),
                expected=tuple((e["doc_id"], e["section_id"]) for e in row["expected"]),
                evidence=tuple(row.get("evidence", ())),
            )
        )
    ids = [q.id for q in questions]
    if len(ids) != len(set(ids)):
        raise ValueError("В датасете повторяются id вопросов")
    return questions
