"""Versioned judge rubric."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from ..utils import hash_obj


@dataclass
class Rubric:
    name: str
    version: str
    scale: list[int]
    criteria: dict[str, str]
    prompt: str

    @property
    def hash(self) -> str:
        return hash_obj(self.__dict__)

    @classmethod
    def load(cls, path: str | Path) -> "Rubric":
        d = yaml.safe_load(Path(path).read_text())
        return cls(name=d["name"], version=str(d["version"]), scale=d["scale"], criteria=d["criteria"], prompt=d["prompt"])
