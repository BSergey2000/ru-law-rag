"""Конфигурация: параметры пайплайна из config.yaml, секреты и адреса из .env."""

import os
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict
from pydantic_settings import BaseSettings, SettingsConfigDict

Device = Literal["auto", "cuda", "cpu"]


class _Section(BaseModel):
    model_config = ConfigDict(extra="forbid")  # опечатка в ключе — ошибка, а не тихий дефолт


class DataConfig(_Section):
    raw_dir: Path = Path("data/raw")


class ChunkingConfig(_Section):
    max_chars: int = 2000


class EmbeddingsConfig(_Section):
    model: str = "BAAI/bge-m3"
    device: Device = "auto"
    batch_size: int = 8
    fp16: bool = True


class DecomposeConfig(_Section):
    enabled: bool = True
    max_queries: int = 3  # на сколько подзапросов можно разбить вопрос
    max_chunks: int = 8  # сколько чанков уходит в ответ, если подзапросов несколько


class RetrievalConfig(_Section):
    decompose: DecomposeConfig = DecomposeConfig()
    mode: Literal["vector", "fulltext", "hybrid"] = "hybrid"
    k: int = 5
    candidates: int = 30
    rrf_k: int = 60
    fts_language: str = "russian"
    log_path: Path = Path("logs/retrieval.jsonl")


class RerankerConfig(_Section):
    enabled: bool = False
    model: str = "BAAI/bge-reranker-v2-m3"
    device: Device = "auto"
    top_n: int = 20


class GenerationConfig(_Section):
    temperature: float = 0.0
    max_tokens: int = 4096


class EvaluationConfig(_Section):
    dataset_path: Path = Path("data/eval/questions.jsonl")
    dataset_name: str = "lawrag-retrieval"
    k_values: list[int] = [1, 3, 5]


class AppConfig(_Section):
    data: DataConfig = DataConfig()
    chunking: ChunkingConfig = ChunkingConfig()
    embeddings: EmbeddingsConfig = EmbeddingsConfig()
    retrieval: RetrievalConfig = RetrievalConfig()
    reranker: RerankerConfig = RerankerConfig()
    generation: GenerationConfig = GenerationConfig()
    evaluation: EvaluationConfig = EvaluationConfig()


class Settings(BaseSettings):
    """Секреты и адреса внешних сервисов. Читаются из окружения и .env."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = ""
    llm_base_url: str = "http://localhost:1234/v1"
    llm_api_key: str = ""
    llm_model: str = ""
    # GigaChat: используется, если LLM_BASE_URL указывает на gigachat
    gigachat_credentials: str = ""
    gigachat_scope: str = "GIGACHAT_API_PERS"
    gigachat_auth_url: str = "https://ngw.devices.sberbank.ru:9443/api/v2/oauth"
    gigachat_ca_bundle: Path = Path("certs/russian_trusted_root_ca.pem")
    langfuse_host: str = "http://localhost:3000"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""


def load_config(path: str | Path | None = None) -> AppConfig:
    """Читает config.yaml. Путь: аргумент → переменная LAWRAG_CONFIG → ./config.yaml."""
    path = Path(path or os.environ.get("LAWRAG_CONFIG", "config.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return AppConfig.model_validate(raw)


def load_settings() -> Settings:
    return Settings()
