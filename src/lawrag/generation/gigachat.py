"""Подключение GigaChat: тот же OpenAI-совместимый протокол, но с двумя особенностями.

1. Вместо постоянного ключа — временный токен (около 30 минут), который выдаётся
   по ключу авторизации (GIGACHAT_CREDENTIALS) и обновляется автоматически.
2. Серверы используют сертификаты Минцифры, поэтому соединение проверяется по
   корневому сертификату из файла (GIGACHAT_CA_BUNDLE). Проверка TLS не отключается.
"""

import ssl
import threading
import time
import uuid
from pathlib import Path

import certifi
import httpx


def is_gigachat(base_url: str) -> bool:
    return "gigachat" in base_url.lower()


def ssl_context(ca_bundle: Path) -> ssl.SSLContext:
    if not ca_bundle.exists():
        raise RuntimeError(
            f"Не найден корневой сертификат Минцифры: {ca_bundle}. Скачайте его с "
            "https://www.gosuslugi.ru/crt и укажите путь в GIGACHAT_CA_BUNDLE."
        )
    context = ssl.create_default_context(cafile=certifi.where())
    context.load_verify_locations(cafile=str(ca_bundle))
    return context


class GigaChatAuth:
    """Выдаёт действующий токен доступа, обновляя его незадолго до истечения."""

    def __init__(self, credentials: str, scope: str, auth_url: str, http: httpx.Client) -> None:
        if not credentials:
            raise RuntimeError("GIGACHAT_CREDENTIALS не задан (см. .env.example)")
        self._credentials = credentials
        self._scope = scope
        self._auth_url = auth_url
        self._http = http
        self._token = ""
        self._expires_at = 0.0
        self._lock = threading.Lock()

    def token(self) -> str:
        with self._lock:
            if time.time() > self._expires_at - 60:
                response = self._http.post(
                    self._auth_url,
                    headers={
                        "Authorization": f"Basic {self._credentials}",
                        "RqUID": str(uuid.uuid4()),
                        "Accept": "application/json",
                    },
                    data={"scope": self._scope},
                )
                response.raise_for_status()
                payload = response.json()
                self._token = payload["access_token"]
                self._expires_at = payload["expires_at"] / 1000  # сервер отдаёт миллисекунды
            return self._token
