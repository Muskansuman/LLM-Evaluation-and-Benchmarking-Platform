"""Versioned prompt templates. The prompt hash is recorded in every run's lineage."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..schemas import Example
from ..utils import hash_obj
from .base import ModelInput


@dataclass
class PromptTemplate:
    name: str
    version: str
    system: str
    templates: dict[str, str]

    @property
    def hash(self) -> str:
        return hash_obj({"name": self.name, "version": self.version, "system": self.system, "templates": self.templates})

    @classmethod
    def load(cls, path: str | Path) -> "PromptTemplate":
        d = yaml.safe_load(Path(path).read_text())
        return cls(name=d["name"], version=str(d["version"]), system=d["system"], templates=d["templates"])

    def render(self, ex: Example) -> ModelInput:
        tmpl = self.templates.get(ex.task) or self.templates["default"]
        context = "\n".join(f"[{i + 1}] {p.text}" for i, p in enumerate(ex.context))
        prompt = tmpl.format(
            input=ex.input,
            context=context,
            instruction=(ex.instruction + "\n") if ex.instruction else "",
            labels=", ".join(ex.metadata.get("labels", [])),
        )
        return ModelInput(example=ex, system=self.system, prompt=prompt)
