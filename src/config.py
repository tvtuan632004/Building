from __future__ import annotations

from pathlib import Path
import yaml


def load_config(path: str | Path = "configs/default.yaml") -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config file not found: {path}")
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def get_model_cfg(cfg: dict, model_name: str) -> dict:
    models = cfg.get("models", {})
    if model_name not in models:
        raise ValueError(f"Unknown model '{model_name}'. Available: {list(models)}")
    return models[model_name]
