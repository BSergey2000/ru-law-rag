"""Реранкер: кросс-энкодер переоценивает пары «запрос — чанк»."""

from dataclasses import replace
from functools import cached_property

from lawrag.config import RerankerConfig
from lawrag.index.embedder import resolve_device
from lawrag.models import RetrievedChunk


class Reranker:
    def __init__(self, cfg: RerankerConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)

    @cached_property
    def _model(self):
        from sentence_transformers import CrossEncoder

        model = CrossEncoder(self.cfg.model, device=self.device)
        if self.device == "cuda":
            model.model.half()
        return model

    def rerank(self, query: str, results: list[RetrievedChunk]) -> list[RetrievedChunk]:
        if not results:
            return []
        scores = self._model.predict([(query, r.chunk.text) for r in results], batch_size=8)
        order = sorted(zip(results, scores, strict=True), key=lambda pair: -float(pair[1]))
        return [
            replace(
                r,
                score=float(s),
                rank=rank,
                retriever=f"{r.retriever}+rerank",
                details={**r.details, "pre_rerank_rank": r.rank},
            )
            for rank, (r, s) in enumerate(order, start=1)
        ]
