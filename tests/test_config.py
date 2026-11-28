from pathlib import Path

import pytest
from pydantic import ValidationError

from lawrag.config import AppConfig, load_config

ROOT = Path(__file__).resolve().parents[1]


def test_repo_config_loads():
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.retrieval.mode in {"vector", "fulltext", "hybrid"}
    assert cfg.evaluation.k_values == [1, 3, 5]


def test_unknown_key_is_rejected():
    with pytest.raises(ValidationError):
        AppConfig.model_validate({"retrieval": {"top_k": 5}})
