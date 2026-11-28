"""Общие типы данных. Слои обмениваются только ими и ничего не знают о виде корпуса.

Всё специфичное для корпуса (глава, название статьи, номер листа и т. п.) лежит
в ``metadata``; индекс, поиск и генерация читают только именованные поля.
"""

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Document:
    """Один исходный документ после загрузки и очистки."""

    doc_id: str  # устойчивый идентификатор, например «152-ФЗ»
    title: str
    text: str
    source_path: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """Фрагмент документа — единица индексации и цитирования."""

    chunk_id: str  # уникален в пределах корпуса
    doc_id: str
    section_id: str  # раздел документа, по которому считается попадание в эталон
    citation: str  # готовая ссылка для ответа, например «152-ФЗ, ст. 9»
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievedChunk:
    """Чанк в выдаче поиска."""

    chunk: Chunk
    score: float
    rank: int  # позиция в выдаче, с 1
    retriever: str  # какой поиск вернул: vector | fulltext | hybrid | …+rerank
    details: dict[str, Any] = field(default_factory=dict)  # напр. позиции до слияния
