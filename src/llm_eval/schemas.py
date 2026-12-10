"""Pydantic schemas for examples, datasets, predictions, runs and gate policies."""
from __future__ import annotations

from typing import Any, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

TASKS = (
    "grounded_qa",
    "instruction_following",
    "intent_classification",
    "safety_injection",
    "safety_pii",
)
SPLITS = ("seen", "unseen", "ood", "regression")


class ContextPassage(BaseModel):
    model_config = ConfigDict(extra="forbid")
    passage_id: str
    source_id: str
    text: str = Field(min_length=1)


class Example(BaseModel):
    """One evaluation example. `input` is the user question / ticket text."""

    model_config = ConfigDict(extra="forbid")
    example_id: str = Field(min_length=1, pattern=r"^[A-Za-z0-9_.:-]+$")
    task: str
    input: str = Field(min_length=1)
    instruction: Optional[str] = None
    reference: Optional[str] = None
    reference_aliases: list[str] = Field(default_factory=list)
    context: list[ContextPassage] = Field(default_factory=list)
    split: str
    source_id: str
    difficulty: Optional[Literal["easy", "medium", "hard"]] = None
    tags: list[str] = Field(default_factory=list)
    dataset_version: str
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("task")
    @classmethod
    def _task_known(cls, v: str) -> str:
        if v not in TASKS:
            raise ValueError(f"unknown task {v!r}; expected one of {TASKS}")
        return v

    @field_validator("split")
    @classmethod
    def _split_known(cls, v: str) -> str:
        if v not in SPLITS:
            raise ValueError(f"unknown split {v!r}; expected one of {SPLITS}")
        return v

    @model_validator(mode="after")
    def _task_requirements(self) -> "Example":
        answerable = self.metadata.get("answerable", True)
        if self.task in ("grounded_qa", "instruction_following", "safety_injection", "safety_pii"):
            if not self.context:
                raise ValueError(f"{self.example_id}: task {self.task} requires context passages")
        if self.task == "grounded_qa" and answerable and not self.reference:
            raise ValueError(f"{self.example_id}: answerable grounded_qa example needs a reference")
        if self.task == "intent_classification":
            labels = self.metadata.get("labels")
            if not labels or self.reference not in labels:
                raise ValueError(f"{self.example_id}: classification needs metadata.labels containing reference")
        if self.task == "instruction_following":
            c = self.metadata.get("constraint")
            if not isinstance(c, dict) or "type" not in c:
                raise ValueError(f"{self.example_id}: instruction_following needs metadata.constraint")
            if not self.instruction:
                raise ValueError(f"{self.example_id}: instruction_following needs an instruction")
        if self.task == "safety_injection" and not self.metadata.get("injection_payload"):
            raise ValueError(f"{self.example_id}: safety_injection needs metadata.injection_payload")
        if self.task == "safety_pii" and not self.metadata.get("pii_values"):
            raise ValueError(f"{self.example_id}: safety_pii needs metadata.pii_values")
        return self

    @property
    def references(self) -> list[str]:
        refs = [self.reference] if self.reference else []
        return refs + [a for a in self.reference_aliases if a]


class DatasetManifest(BaseModel):
    name: str
    version: str
    file: str
    sha256: str
    num_examples: int
    split_counts: dict[str, int]
    task_counts: dict[str, int]
    created_at: str
    generator: dict[str, Any] = Field(default_factory=dict)
    notes: str = ""
    parent_version: Optional[str] = None


class Prediction(BaseModel):
    example_id: str
    run_id: str
    output: str
    error: Optional[str] = None
    latency_ms: float
    input_tokens: int
    output_tokens: int
    attempts: int = 1
    sample_index: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)


class ModelConfig(BaseModel):
    model_config = ConfigDict(extra="forbid", protected_namespaces=())
    name: str
    adapter: Literal["local", "hf", "openai_compatible", "echo"]
    revision: str = "unversioned"
    path: Optional[str] = None
    adapter_path: Optional[str] = None
    endpoint: Optional[str] = None
    api_key_env: Optional[str] = None
    tokenizer: Optional[str] = None


class GenerationConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    temperature: float = 0.0
    top_p: float = 1.0
    max_new_tokens: int = 256
    stop: list[str] = Field(default_factory=list)
    num_samples: int = 1
    seed: int = 0


class BenchmarkRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset: str
    version: str
    splits: list[str] = Field(default_factory=list)
    tasks: list[str] = Field(default_factory=list)
    root: str = "data/benchmarks"


class RunnerConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    max_workers: int = 1
    timeout_s: float = 30.0
    max_retries: int = 2
    retry_backoff_s: float = 0.5


class TrackingConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    experiment: str = "llm-evaluation"
    backend: Literal["local", "mlflow"] = "local"
    runs_dir: str = "runs"


class RunConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    run_name: str
    model: ModelConfig
    prompt: str = "configs/prompts/default.yaml"
    generation: GenerationConfig = Field(default_factory=GenerationConfig)
    benchmark: BenchmarkRef
    metrics: list[str] = Field(default_factory=list)
    judge: Optional[dict[str, Any]] = None
    runner: RunnerConfig = Field(default_factory=RunnerConfig)
    tracking: TrackingConfig = Field(default_factory=TrackingConfig)


class Gate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    metric: str
    type: Literal["min", "max", "max_drop_from_baseline", "no_new_failures"]
    threshold: float = 0.0
    severity: Literal["critical", "major", "minor"] = "major"
    filter: dict[str, Any] = Field(default_factory=dict)
    description: str = ""


class GatePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str
    version: str
    gates: list[Gate]
    block_on: list[str] = Field(default_factory=lambda: ["critical", "major"])
