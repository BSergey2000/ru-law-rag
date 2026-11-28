"""Эмбеддинги локальной моделью (sentence-transformers)."""

from functools import cached_property

from lawrag.config import EmbeddingsConfig


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


class Embedder:
    def __init__(self, cfg: EmbeddingsConfig) -> None:
        self.cfg = cfg
        self.device = resolve_device(cfg.device)

    @cached_property
    def _model(self):
        from sentence_transformers import SentenceTransformer  # тяжёлый импорт — по требованию

        model = SentenceTransformer(self.cfg.model, device=self.device)
        if self.cfg.fp16 and self.device == "cuda":
            model.half()
        return model

    @property
    def dimension(self) -> int:
        return len(self.embed(["размерность"])[0])

    def embed(self, texts: list[str], show_progress: bool = False) -> list[list[float]]:
        vectors = self._model.encode(
            texts,
            batch_size=self.cfg.batch_size,
            normalize_embeddings=True,
            show_progress_bar=show_progress,
        )
        return vectors.astype("float32").tolist()
