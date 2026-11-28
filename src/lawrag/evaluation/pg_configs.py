"""Конфигурации собственного поиска для сравнения на стенде.

Это единственный модуль оценки, который знает о PgRetriever; сам стенд (runner)
работает с любым объектом, реализующим интерфейс Retriever.
"""

from lawrag.config import AppConfig, Settings
from lawrag.generation.llm import LLM
from lawrag.index.embedder import Embedder
from lawrag.retrieval.base import Retriever
from lawrag.retrieval.decompose import DecomposingRetriever
from lawrag.retrieval.reranker import Reranker
from lawrag.retrieval.retriever import PgRetriever

CONFIGS: dict[str, tuple[str, bool]] = {  # имя → (режим поиска, реранкер)
    "vector": ("vector", False),
    "fulltext": ("fulltext", False),
    "hybrid": ("hybrid", False),
    "hybrid+rerank": ("hybrid", True),
    "hybrid+rerank+decompose": ("hybrid", True),  # плюс разбиение на подзапросы (вызовы LLM)
}


def build_retrievers(cfg: AppConfig, settings: Settings, names: list[str]) -> list[Retriever]:
    unknown = [n for n in names if n not in CONFIGS]
    if unknown:
        raise ValueError(f"Неизвестные конфигурации: {unknown}. Доступны: {list(CONFIGS)}")
    embedder = Embedder(cfg.embeddings)  # модели общие для всех конфигураций
    reranker = Reranker(cfg.reranker)
    retrievers: list[Retriever] = []
    for name in names:
        mode, rerank = CONFIGS[name]
        variant = cfg.model_copy(deep=True)
        variant.retrieval.mode = mode  # type: ignore[assignment]
        variant.reranker.enabled = rerank
        retriever: Retriever = PgRetriever(
            variant, settings, embedder, reranker if rerank else None, log=False
        )
        if name.endswith("+decompose"):
            llm = LLM(settings, cfg.generation)
            retriever = DecomposingRetriever(retriever, llm, cfg.retrieval.decompose)
        retrievers.append(retriever)
    return retrievers
