"""Единственное место, где выбираются загрузчик и нарезка для текущего корпуса.

Чтобы перейти на другой корпус (PDF, сканы, выгрузки 1С), достаточно написать
новый загрузчик и нарезку и подставить их здесь — остальные слои не меняются.
"""

from pathlib import Path

from lawrag.chunking.law import chunk_document
from lawrag.loaders.pravo_html import load_directory
from lawrag.models import Chunk, Document


def load_documents(raw_dir: Path) -> list[Document]:
    return load_directory(raw_dir)


def chunk(doc: Document, max_chars: int) -> list[Chunk]:
    return chunk_document(doc, max_chars)
