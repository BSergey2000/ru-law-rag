"""LLM через OpenAI-совместимый адрес: локальная модель (LM Studio) или облачная."""

from dataclasses import dataclass

import httpx
from openai import OpenAI

from lawrag import tracing
from lawrag.config import GenerationConfig, Settings
from lawrag.generation.gigachat import GigaChatAuth, is_gigachat, ssl_context


@dataclass(frozen=True)
class LLMReply:
    text: str
    model: str
    usage: dict[str, int]


class LLM:
    def __init__(self, settings: Settings, cfg: GenerationConfig) -> None:
        if not settings.llm_model:
            raise RuntimeError("LLM_MODEL не задан (см. .env.example)")
        self.model = settings.llm_model
        self.cfg = cfg
        self._auth: GigaChatAuth | None = None
        http_client = None
        if is_gigachat(settings.llm_base_url):
            http_client = httpx.Client(verify=ssl_context(settings.gigachat_ca_bundle), timeout=120)
            self._auth = GigaChatAuth(
                settings.gigachat_credentials,
                settings.gigachat_scope,
                settings.gigachat_auth_url,
                http_client,
            )
        self._client = OpenAI(
            base_url=settings.llm_base_url,
            api_key=settings.llm_api_key or "not-needed",
            http_client=http_client,
        )

    def chat(
        self, messages: list[dict[str, str]], max_tokens: int | None = None, name: str = "llm"
    ) -> LLMReply:
        params = {
            "temperature": self.cfg.temperature,
            "max_tokens": max_tokens or self.cfg.max_tokens,
        }
        with tracing.observation(
            name, as_type="generation", model=self.model, input=messages, model_parameters=params
        ) as generation:
            if self._auth:
                self._client.api_key = self._auth.token()  # временный токен, обновляется сам
            response = self._client.chat.completions.create(
                model=self.model, messages=messages, **params
            )
            usage = response.usage
            reply = LLMReply(
                text=response.choices[0].message.content or "",
                model=response.model or self.model,
                usage={
                    "input": getattr(usage, "prompt_tokens", 0) or 0,
                    "output": getattr(usage, "completion_tokens", 0) or 0,
                },
            )
            generation.update(output=reply.text, usage_details=reply.usage)
            return reply
