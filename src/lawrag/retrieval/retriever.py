"""Поиск по индексу: режим (vector | fulltext | hybrid) и реранкер задаются конфигом."""

from functools import cached_property

import psycopg

from lawrag.config import AppConfig, Settings
from lawrag.index import store
from lawrag.index.embedder import Embedder
from lawrag.models import RetrievedChunk
from lawrag.retrieval import pg
from lawrag.retrieval.fusion import rrf
from lawrag.retrieval.log import log_retrieval
from lawrag.retrieval.reranker import Reranker


class PgRetriever:
    def __init__(
        self,
        cfg: AppConfig,
        settings: Settings,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        log: bool = True,
    ) -> None:
        self.cfg = cfg
        self._settings = settings
        self._embedder = embedder or Embedder(cfg.embeddings)
        self._reranker = reranker or (Reranker(cfg.reranker) if cfg.reranker.enabled else None)
        self._log = log
        self.name = cfg.retrieval.mode + ("+rerank" if cfg.reranker.enabled else "")

    @cached_property
    def _conn(self) -> psycopg.Connection:
        conn = store.connect(self._settings.database_url)
        conn.autocommit = True
        return conn

    def _candidates(self, query: str, n: int) -> list[RetrievedChunk]:
        r = self.cfg.retrieval
        if r.mode == "fulltext":
            return pg.fulltext_search(self._conn, query, n, r.fts_language)
        vector = pg.vector_search(self._conn, self._embedder.embed([query])[0], n)
        if r.mode == "vector":
            return vector
        fulltext = pg.fulltext_search(self._conn, query, n, r.fts_language)
        return rrf({"vector": vector, "fulltext": fulltext}, r.rrf_k)

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]:
        k = k or self.cfg.retrieval.k
        if self._reranker:
            pool = self._candidates(query, max(self.cfg.retrieval.candidates, k))
            results = self._reranker.rerank(query, pool[: max(self.cfg.reranker.top_n, k)])[:k]
        else:
            n = k if self.cfg.retrieval.mode != "hybrid" else max(self.cfg.retrieval.candidates, k)
            results = self._candidates(query, n)[:k]
        if self._log:
            log_retrieval(self.cfg.retrieval.log_path, query, self.name, results)
        return results

    def close(self) -> None:
        if "_conn" in self.__dict__:
            self._conn.close()
