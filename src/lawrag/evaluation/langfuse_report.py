"""Запись оценки в Langfuse: датасет вопросов и по одному запуску (dataset run) на конфигурацию.

Трейсы пишутся через SDK, а элементы запуска и оценки — через публичный REST API:
функция экспериментов SDK 5.x не работает с сервером Langfuse 3.
"""

from collections.abc import Sequence
from typing import Any

import httpx

from lawrag.config import Settings
from lawrag.evaluation.dataset import Question
from lawrag.evaluation.runner import ConfigResult


def rest_client(settings: Settings) -> httpx.Client:
    return httpx.Client(
        base_url=f"{settings.langfuse_host.rstrip('/')}/api/public",
        auth=(settings.langfuse_public_key, settings.langfuse_secret_key),
        timeout=30,
    )


def _item_id(dataset_name: str, question_id: str) -> str:
    return f"{dataset_name}-{question_id}"


def _post(http: httpx.Client, path: str, payload: dict) -> dict:
    response = http.post(path, json=payload)
    response.raise_for_status()
    return response.json()


def sync_dataset(client: Any, dataset_name: str, questions: Sequence[Question]) -> None:
    """Создаёт датасет и его элементы; повторный вызов обновляет их по id."""
    client.create_dataset(
        name=dataset_name, description="Вопросы для оценки векторного поиска (эталон — разделы)"
    )
    for q in questions:
        client.create_dataset_item(
            dataset_name=dataset_name,
            id=_item_id(dataset_name, q.id),
            input={"question": q.question},
            expected_output={"expected": [{"doc_id": d, "section_id": s} for d, s in q.expected]},
            metadata={"question_id": q.id, "type": q.type},
        )


def log_run(
    client: Any,
    http: httpx.Client,
    dataset_name: str,
    result: ConfigResult,
    run_name: str,
    extra_scores: dict[str, float] | None = None,
) -> str:
    """Записывает результаты конфигурации как запуск на датасете. Возвращает ссылку на запуск.

    На каждый вопрос — трейс с выдачей (чанки, оценки, позиции) и метриками hit/recall/MRR;
    средние по запуску — оценки самого запуска и его метаданные.
    """
    traces: dict[str, str] = {}
    for r in result.questions:
        with client.start_as_current_observation(
            name=f"eval {result.name}",
            as_type="retriever",
            input={"question": r.question.question},
            output={"chunks": r.chunks},
            metadata={"question_id": r.question.id, "type": r.question.type},
        ):
            traces[r.question.id] = client.get_current_trace_id()
    client.flush()

    totals = {f"avg_{name}": round(value, 4) for name, value in result.mean.items()}
    totals.update({name: round(value, 4) for name, value in (extra_scores or {}).items()})
    run_id = ""
    for r in result.questions:
        trace_id = traces[r.question.id]
        item = _post(
            http,
            "/dataset-run-items",
            {
                "runName": run_name,
                "runDescription": f"Поиск: {result.name}",
                "metadata": {"retriever": result.name, **totals},
                "datasetItemId": _item_id(dataset_name, r.question.id),
                "traceId": trace_id,
            },
        )
        run_id = item["datasetRunId"]
        for name, value in r.scores.items():
            _post(
                http,
                "/scores",
                {"traceId": trace_id, "name": name, "value": value, "dataType": "NUMERIC"},
            )
    for name, value in totals.items():
        _post(
            http,
            "/scores",
            {"datasetRunId": run_id, "name": name, "value": value, "dataType": "NUMERIC"},
        )

    project_id = http.get("/projects").json()["data"][0]["id"]
    dataset_id = http.get(f"/v2/datasets/{dataset_name}").json()["id"]
    host = str(http.base_url).removesuffix("/api/public/").removesuffix("/api/public")
    return f"{host}/project/{project_id}/datasets/{dataset_id}/runs/{run_id}"
