"""Hugging Face Transformers adapter (optionally with a PEFT/LoRA adapter).

Requires the `hf` extra: pip install -e ".[hf]". Not exercised in the bundled results because
huggingface.co was not reachable from the build environment; see README "Running with Qwen".
"""
from __future__ import annotations

import time

from ..schemas import GenerationConfig, ModelConfig
from .base import Generation, ModelAdapter, ModelInput


class HFTransformersAdapter(ModelAdapter):
    def __init__(self, cfg: ModelConfig, device: str | None = None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - optional dependency
            raise ImportError("HF adapter needs `pip install -e .[hf]`") from exc
        self._torch = torch
        self.name = cfg.name
        if cfg.revision in (None, "", "unversioned") or cfg.revision.startswith("<"):
            raise ValueError("pin an immutable model revision (commit hash) for reproducible runs")
        self.revision = cfg.revision
        src = cfg.path or cfg.name
        self.tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer or src, revision=cfg.revision)
        self.model = AutoModelForCausalLM.from_pretrained(src, revision=cfg.revision, torch_dtype="auto")
        if cfg.adapter_path:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, cfg.adapter_path)
            self.adapter_path = cfg.adapter_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def generate(self, inp: ModelInput, gen: GenerationConfig, sample_index: int = 0) -> Generation:
        torch = self._torch
        text = self.tokenizer.apply_chat_template(inp.messages, tokenize=False, add_generation_prompt=True)
        enc = self.tokenizer(text, return_tensors="pt").to(self.device)
        do_sample = gen.temperature > 0
        torch.manual_seed(gen.seed * 1000 + sample_index)
        t0 = time.perf_counter()
        with torch.no_grad():
            out = self.model.generate(
                **enc,
                max_new_tokens=gen.max_new_tokens,
                do_sample=do_sample,
                temperature=gen.temperature if do_sample else None,
                top_p=gen.top_p if do_sample else None,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new = out[0, enc["input_ids"].shape[1]:]
        completion = self.tokenizer.decode(new, skip_special_tokens=True)
        for stop in gen.stop:
            if stop and stop in completion:
                completion = completion.split(stop)[0]
        return Generation(text=completion.strip(), input_tokens=int(enc["input_ids"].shape[1]),
                          output_tokens=int(new.shape[0]), metadata={"generate_s": time.perf_counter() - t0})
