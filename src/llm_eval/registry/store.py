"""Local run registry: one directory per run plus a SQLite index. Optional MLflow mirroring."""
from __future__ import annotations

import json
import platform
import sqlite3
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

from ..utils import read_jsonl, write_jsonl

ARTIFACTS = ("predictions", "scores", "judgements", "review_queue")


def environment_info() -> dict:
    pkgs = {}
    for p in ("pydantic", "pandas", "numpy", "scikit-learn", "pyyaml", "transformers", "torch"):
        try:
            pkgs[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    return {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.machine(),
            "packages": pkgs}


class RunStore:
    def __init__(self, runs_dir: str | Path = "runs"):
        self.root = Path(runs_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        self.db = self.root / "registry.sqlite"
        with sqlite3.connect(self.db) as con:
            con.execute("""CREATE TABLE IF NOT EXISTS runs (
                run_id TEXT PRIMARY KEY, run_name TEXT, experiment TEXT, created_at TEXT, model TEXT,
                model_revision TEXT, dataset TEXT, dataset_sha256 TEXT, prompt_hash TEXT, config_hash TEXT,
                fingerprint TEXT, predictions_sha256 TEXT, quality REAL, summary_json TEXT)""")

    def run_dir(self, run_id: str) -> Path:
        return self.root / run_id

    def save(self, run_id: str, lineage: dict, summary: dict, artifacts: dict[str, list[dict]], extra: dict[str, Any]) -> Path:
        d = self.run_dir(run_id)
        d.mkdir(parents=True, exist_ok=False)
        (d / "lineage.json").write_text(json.dumps(lineage, indent=2))
        (d / "summary.json").write_text(json.dumps(summary, indent=2))
        for name, rows in artifacts.items():
            write_jsonl(d / f"{name}.jsonl", rows)
        for name, obj in extra.items():
            (d / f"{name}.json").write_text(json.dumps(obj, indent=2, default=str))
        with sqlite3.connect(self.db) as con:
            con.execute("INSERT INTO runs VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", (
                run_id, lineage["run_name"], lineage["experiment"], lineage["created_at"], lineage["model"]["name"],
                lineage["model"]["revision"], f'{lineage["dataset"]["name"]}@{lineage["dataset"]["version"]}',
                lineage["dataset"]["sha256"], lineage["prompt"]["hash"], lineage["config_hash"], lineage["fingerprint"],
                lineage["outputs"]["predictions_sha256"], summary["overall"]["quality_score"]["mean"], json.dumps(summary)))
        return d

    def load(self, run_id: str) -> dict:
        d = self.run_dir(run_id)
        if not d.exists():
            matches = sorted(p.name for p in self.root.iterdir() if p.is_dir() and p.name.startswith(run_id))
            if len(matches) != 1:
                raise FileNotFoundError(f"run {run_id!r} not found (matches: {matches})")
            d = self.root / matches[0]
        out: dict[str, Any] = {"lineage": json.loads((d / "lineage.json").read_text()),
                               "summary": json.loads((d / "summary.json").read_text()), "dir": str(d)}
        for name in ARTIFACTS:
            f = d / f"{name}.jsonl"
            out[name] = list(read_jsonl(f)) if f.exists() else []
        for f in d.glob("*.json"):
            if f.stem not in ("lineage", "summary"):
                out[f.stem] = json.loads(f.read_text())
        return out

    def list(self) -> list[dict]:
        with sqlite3.connect(self.db) as con:
            con.row_factory = sqlite3.Row
            return [dict(r) for r in con.execute(
                "SELECT run_id, run_name, model, model_revision, dataset, quality, fingerprint, predictions_sha256, created_at "
                "FROM runs ORDER BY created_at")]


def mirror_to_mlflow(lineage: dict, summary: dict, run_dir: Path) -> None:  # pragma: no cover - optional
    import mlflow

    mlflow.set_experiment(lineage["experiment"])
    with mlflow.start_run(run_name=lineage["run_id"]):
        mlflow.log_params({"model": lineage["model"]["name"], "model_revision": lineage["model"]["revision"],
                           "dataset": f'{lineage["dataset"]["name"]}@{lineage["dataset"]["version"]}',
                           "dataset_sha256": lineage["dataset"]["sha256"], "prompt_hash": lineage["prompt"]["hash"],
                           "config_hash": lineage["config_hash"]})
        mlflow.log_metric("quality_score", summary["overall"]["quality_score"]["mean"])
        for sp, v in summary["split"].items():
            mlflow.log_metric(f"quality_{sp}", v["quality_score"]["mean"])
        mlflow.log_artifacts(str(run_dir))
