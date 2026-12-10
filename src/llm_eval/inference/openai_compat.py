"""Adapter for OpenAI-compatible chat completion endpoints (vLLM, TGI, hosted APIs)."""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

from ..schemas import GenerationConfig, ModelConfig
from ..utils import approx_token_count
from .base import Generation, MalformedResponseError, ModelAdapter, ModelInput, RateLimitError


class OpenAICompatibleAdapter(ModelAdapter):
    def __init__(self, cfg: ModelConfig, timeout_s: float = 60.0, opener=None):
        if not cfg.endpoint:
            raise ValueError("openai_compatible adapter needs model.endpoint")
        self.name, self.revision = cfg.name, cfg.revision
        self.endpoint = cfg.endpoint.rstrip("/") + "/chat/completions"
        self.api_key = os.environ.get(cfg.api_key_env, "") if cfg.api_key_env else ""
        self.timeout_s = timeout_s
        self._open = opener or urllib.request.urlopen

    def generate(self, inp: ModelInput, gen: GenerationConfig, sample_index: int = 0) -> Generation:
        body = {"model": self.name, "messages": inp.messages, "temperature": gen.temperature, "top_p": gen.top_p,
                "max_tokens": gen.max_new_tokens, "seed": gen.seed * 1000 + sample_index}
        if gen.stop:
            body["stop"] = gen.stop
        req = urllib.request.Request(self.endpoint, data=json.dumps(body).encode(), method="POST",
                                     headers={"Content-Type": "application/json",
                                              **({"Authorization": f"Bearer {self.api_key}"} if self.api_key else {})})
        try:
            with self._open(req, timeout=self.timeout_s) as resp:
                payload = json.loads(resp.read().decode())
        except urllib.error.HTTPError as exc:
            if exc.code == 429:
                raise RateLimitError("429 from endpoint") from exc
            raise
        except json.JSONDecodeError as exc:
            raise MalformedResponseError("endpoint returned non-JSON") from exc
        try:
            text = payload["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise MalformedResponseError(f"unexpected response shape: {str(payload)[:200]}") from exc
        usage = payload.get("usage") or {}
        return Generation(text=text.strip(),
                          input_tokens=int(usage.get("prompt_tokens") or approx_token_count(inp.system + inp.prompt)),
                          output_tokens=int(usage.get("completion_tokens") or approx_token_count(text)),
                          metadata={"model_reported": payload.get("model")})
