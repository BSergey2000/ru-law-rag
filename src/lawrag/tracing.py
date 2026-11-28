"""Трейсинг в Langfuse. Если ключи не заданы или init_tracing не вызван — всё работает без него."""

import atexit
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from lawrag.config import Settings

_client: Any = None


class _NoopObservation:
    def update(self, **_: Any) -> None:
        pass


def init_tracing(settings: Settings) -> bool:
    """Подключает Langfuse. Возвращает False, если ключей нет."""
    global _client
    if _client is not None:
        return True
    if not (settings.langfuse_public_key and settings.langfuse_secret_key):
        return False
    from langfuse import Langfuse

    _client = Langfuse(
        public_key=settings.langfuse_public_key,
        secret_key=settings.langfuse_secret_key,
        host=settings.langfuse_host,
    )
    atexit.register(_client.flush)
    return True


def client() -> Any:
    """Клиент Langfuse или None, если трейсинг выключен."""
    return _client


@contextmanager
def observation(name: str, as_type: str = "span", **kwargs: Any) -> Iterator[Any]:
    """Спан Langfuse: span | retriever | generation | chain."""
    if _client is None:
        yield _NoopObservation()
        return
    with _client.start_as_current_observation(name=name, as_type=as_type, **kwargs) as obs:
        yield obs


@contextmanager
def root_observation(name: str, session_id: str | None = None, **kwargs: Any) -> Iterator[Any]:
    """Корневой спан нового трейса, привязанный к сессии (диалогу).

    Начинается с пустого контекста OpenTelemetry: иначе внутри веб-сервера спан получает
    постороннего родителя, и Langfuse не считает его корнем (трейс остаётся без имени и входа).
    """
    if _client is None:
        yield _NoopObservation()
        return
    from langfuse import propagate_attributes
    from opentelemetry import context as otel_context

    token = otel_context.attach(otel_context.Context())
    try:
        with (
            propagate_attributes(session_id=session_id),
            _client.start_as_current_observation(name=name, as_type="span", **kwargs) as obs,
        ):
            yield obs
    finally:
        otel_context.detach(token)


def current_trace() -> tuple[str | None, str | None]:
    """(id, ссылка) текущего трейса."""
    if _client is None:
        return None, None
    trace_id = _client.get_current_trace_id()
    return trace_id, _client.get_trace_url(trace_id=trace_id) if trace_id else None
