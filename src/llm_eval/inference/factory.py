"""Build a model adapter from a ModelConfig."""
from __future__ import annotations

from ..schemas import ModelConfig
from .base import EchoAdapter, ModelAdapter


def build_adapter(cfg: ModelConfig, timeout_s: float = 60.0) -> ModelAdapter:
    if cfg.adapter == "local":
        from .local_models import load_local_model

        if not cfg.path:
            raise ValueError("local adapter needs model.path")
        model = load_local_model(cfg.path, cfg.revision)
        model.name = cfg.name
        return model
    if cfg.adapter == "hf":
        from .hf import HFTransformersAdapter

        return HFTransformersAdapter(cfg)
    if cfg.adapter == "openai_compatible":
        from .openai_compat import OpenAICompatibleAdapter

        return OpenAICompatibleAdapter(cfg, timeout_s=timeout_s)
    if cfg.adapter == "echo":
        return EchoAdapter()
    raise ValueError(cfg.adapter)
