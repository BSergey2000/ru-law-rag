"""Интерфейс поиска. Его же реализуют обёртки над сторонними движками для стенда оценки."""

from typing import Protocol

from lawrag.models import RetrievedChunk


class Retriever(Protocol):
    name: str

    def search(self, query: str, k: int | None = None) -> list[RetrievedChunk]: ...
