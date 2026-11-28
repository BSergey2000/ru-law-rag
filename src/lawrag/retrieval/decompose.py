"""Разбиение составного вопроса на подзапросы.

Обёртка над любым поиском: LLM решает, нужен ли один поисковый запрос или несколько
(сравнение, несколько тем, вопрос на стыке документов), каждый подзапрос ищется
отдельно, выдачи чередуются. Простые вопросы проходят без изменений.
"""

import json
import re
from dataclasses import replace

from lawrag import tracing
from lawrag.config import DecomposeConfig
from lawrag.generation.llm import LLM
from lawrag.models import RetrievedChunk
from lawrag.retrieval.base import Retriever

DECOMPOSE_PROMPT = """\
Ты готовишь поисковые запросы к базе документов. По вопросу пользователя реши, сколько
отдельных запросов нужно, чтобы найти все фрагменты для ответа.

- Простой вопрос об одном предмете: верни его одним запросом без изменений.
- Составной вопрос (сравнение двух вещей, несколько тем, «и … и …», вопрос, затрагивающий
  разные документы или разные стороны одного явления): верни от 2 до {max_queries} запросов,
  по одному на каждую часть.

Каждый запрос должен быть понятен сам по себе: повтори в нём предмет и название документа,
если они есть в вопросе. Не добавляй фактов, которых нет в вопросе, и не отвечай на вопрос.

Верни только JSON: {{"queries": ["…", "…"]}}"""


def parse_queries(raw: str, fallback: str, max_queries: int) -> list[str]:
    """Достаёт список подзапросов из ответа модели; при любой проблеме — исходный вопрос."""
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            queries = json.loads(match.group(0)).get("queries")
        except (json.JSONDecodeError, AttributeError):
            queries = None
        if isinstance(queries, list):
            cleaned = [q.strip() for q in queries if isinstance(q, str) and q.strip()]
            unique = list(dict.fromkeys(cleaned))[:max_queries]
            if unique:
                return unique
    return [fallback]


def interleave(
    rankings: list[tuple[str, list[RetrievedChunk]]], limit: int
) -> list[RetrievedChunk]:
    """Чередует выдачи подзапросов (первый от каждого, второй от каждого…), убирая повторы."""
    merged: list[RetrievedChunk] = []
    seen: set[str] = set()
    depth = max((len(results) for _, results in rankings), default=0)
    for position in range(depth):
        for query, results in rankings:
            if position >= len(results) or len(merged) >= limit:
                continue
            r = results[position]
            if r.chunk.chunk_id in seen:
                continue
            seen.add(r.chunk.chunk_id)
            merged.append(
                replace(
                    r,
                    rank=len(merged) + 1,
                    details={**r.details, "query": query, "query_rank": r.rank},
                )
            )
    return merged


class DecomposingRetriever:
    def __init__(self, base: Retriever, llm: LLM, cfg: DecomposeConfig) -> None:
        self.base = base
        self.llm = llm
        self.cfg = cfg
        self.name = f"{base.name}+decompose"

    def plan(self, query: str) -> list[str]:
        prompt = DECOMPOSE_PROMPT.format(max_queries=self.cfg.max_queries)
        reply = self.llm.chat(
            [{"role": "system", "content": prompt}, {"role": "user", "content": query}],
            name="decompose",
        )
        return parse_queries(reply.text, query, self.cfg.max_queries)

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        queries = self.plan(query)
        if len(queries) == 1:
            return self.base.search(queries[0], k)
        with tracing.observation("subqueries", input=queries) as span:
            rankings = [(q, self.base.search(q, k)) for q in queries]
            limit = max(self.cfg.max_chunks, k or 0)
            merged = interleave(rankings, limit)
            span.update(output=[r.chunk.chunk_id for r in merged])
        return merged
