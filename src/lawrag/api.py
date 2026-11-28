"""Тонкий FastAPI поверх тех же функций, что вызывает консольный чат."""

import uuid
from dataclasses import asdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from lawrag import corpus
from lawrag.config import load_config, load_settings
from lawrag.graph import Assistant, build_assistant
from lawrag.index.pipeline import build_index

app = FastAPI(title="lawrag", description="RAG-ассистент по документам")
CHAT_PAGE = Path(__file__).parent / "static" / "chat.html"


@lru_cache(maxsize=1)
def get_assistant() -> Assistant:
    return build_assistant(load_config(), load_settings())


class AskRequest(BaseModel):
    question: str = Field(min_length=1)
    thread_id: str | None = Field(None, description="id диалога; пусто — начать новый")


class AskResponse(BaseModel):
    thread_id: str
    answer: str  # ответ с блоком источников
    standalone_question: str
    citations: list[dict[str, Any]]  # источник (закон, статья), цитата, проверена ли дословно
    chunks: list[dict[str, Any]]  # лог чанков: id, источник, оценка, позиция
    trace_url: str | None


class IndexedDocument(BaseModel):
    doc_id: str
    title: str
    sections: int
    chunks: int


@app.get("/", include_in_schema=False)
def chat_page() -> FileResponse:
    """Простая веб-страница чата; работает через POST /ask."""
    return FileResponse(CHAT_PAGE, media_type="text/html; charset=utf-8")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ask")
def ask(request: AskRequest, assistant: Assistant = Depends(get_assistant)) -> AskResponse:  # noqa: B008
    result = assistant.ask(request.question, request.thread_id or uuid.uuid4().hex[:8])
    return AskResponse(
        thread_id=result.thread_id,
        answer=result.text,
        standalone_question=result.standalone_question,
        citations=[asdict(c) for c in result.answer.citations],
        chunks=result.chunks,
        trace_url=result.trace_url,
    )


@app.post("/index")
def index() -> list[IndexedDocument]:
    cfg = load_config()
    documents = corpus.load_documents(cfg.data.raw_dir)
    reports = build_index(documents, corpus.chunk, cfg, load_settings())
    return [IndexedDocument(**asdict(r)) for r in reports]
