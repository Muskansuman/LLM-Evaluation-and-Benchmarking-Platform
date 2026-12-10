"""End-to-end evaluation run: dataset -> prompts -> inference -> metrics -> judge -> analysis -> registry."""
from __future__ import annotations

import datetime as dt
import time
from pathlib import Path
from typing import Callable

import numpy as np
import yaml

from .analysis.errors import error_analysis
from .datasets.loader import load_dataset
from .human_review.review import build_queue
from .inference.base import ModelAdapter
from .inference.factory import build_adapter
from .inference.prompts import PromptTemplate
from .inference.runner import run_inference
from .judges.judges import HeuristicJudge, LLMJudge, run_judge
from .judges.rubric import Rubric
from .metrics.aggregate import summarize
from .metrics.scoring import score_example
from .registry.store import RunStore, environment_info, mirror_to_mlflow
from .schemas import ModelConfig, RunConfig
from .utils import hash_obj, sha256_file


def load_run_config(path: str | Path) -> RunConfig:
    return RunConfig.model_validate(yaml.safe_load(Path(path).read_text()))


def _predictions_hash(preds: list[dict]) -> str:
    """Content hash of outputs only (excludes latency), used for reproducibility checks."""
    rows = sorted((p["example_id"], p["sample_index"], p["output"], p["error"] or "") for p in preds)
    return "sha256:" + hash_obj(rows)


def execute(cfg: RunConfig, adapter: ModelAdapter | None = None, previous_run: str | None = None,
            progress: Callable[[int, int], None] | None = None, base_dir: str | Path = ".") -> str:
    base_dir = Path(base_dir)
    ds_root = base_dir / cfg.benchmark.root
    examples, manifest = load_dataset(ds_root, cfg.benchmark.dataset, cfg.benchmark.version,
                                      cfg.benchmark.splits, cfg.benchmark.tasks)
    if not examples:
        raise ValueError("benchmark selection is empty")
    prompt = PromptTemplate.load(base_dir / cfg.prompt)
    if adapter is None:
        mcfg = cfg.model
        if mcfg.path and not Path(mcfg.path).is_absolute():
            mcfg = mcfg.model_copy(update={"path": str(base_dir / mcfg.path)})
        adapter = build_adapter(mcfg, cfg.runner.timeout_s)
    ex_map = {e.example_id: e for e in examples}
    inputs = [prompt.render(e) for e in examples]

    config_dict = cfg.model_dump()
    config_hash = "sha256:" + hash_obj({k: v for k, v in config_dict.items() if k not in ("run_name", "tracking", "runner")})
    fingerprint = hash_obj({"model": adapter.name, "revision": adapter.revision, "dataset_sha256": manifest.sha256,
                            "prompt": prompt.hash, "generation": config_dict["generation"],
                            "splits": sorted(cfg.benchmark.splits), "tasks": sorted(cfg.benchmark.tasks)})
    created = dt.datetime.now(dt.timezone.utc)
    run_id = f"{cfg.run_name}-{created.strftime('%Y%m%dT%H%M%S%f')[:-3]}-{fingerprint[:8]}"

    t0 = time.perf_counter()
    preds = [p.model_dump() for p in run_inference(adapter, inputs, cfg.generation, cfg.runner, run_id, progress)]
    wall = time.perf_counter() - t0

    scores = []
    for p in preds:
        s = score_example(ex_map[p["example_id"]], p["output"], p["error"])
        s["sample_index"] = p["sample_index"]
        scores.append(s)
    s0 = [s for s in scores if s["sample_index"] == 0]
    p0 = [p for p in preds if p["sample_index"] == 0]
    summary = summarize(s0, p0, ex_map, wall)
    summary["runtime"]["wall_time_s_all_samples"] = wall
    summary["runtime"]["num_predictions"] = len(preds)

    if cfg.generation.num_samples > 1:
        per = []
        for k in range(cfg.generation.num_samples):
            sk = [s for s in scores if s["sample_index"] == k]
            pk = [p for p in preds if p["sample_index"] == k]
            sm = summarize(sk, pk, ex_map, wall)
            per.append({"overall": sm["overall"]["quality_score"]["mean"],
                        **{f"split.{sp}": v["quality_score"]["mean"] for sp, v in sm["split"].items()},
                        **{f"task.{t}": v["quality_score"]["mean"] for t, v in sm["task"].items()}})
        keys = per[0].keys()
        summary["variability"] = {"num_samples": len(per), "temperature": cfg.generation.temperature,
                                  "metrics": {k: {"mean": float(np.mean([r[k] for r in per])),
                                                  "std": float(np.std([r[k] for r in per], ddof=1)),
                                                  "min": float(np.min([r[k] for r in per])),
                                                  "max": float(np.max([r[k] for r in per]))} for k in keys}}

    judgements: list[dict] = []
    if cfg.judge:
        rubric = Rubric.load(base_dir / cfg.judge.get("rubric", "configs/metrics/judge_rubric_v1.yaml"))
        if cfg.judge.get("type", "heuristic") == "heuristic":
            judge = HeuristicJudge(rubric)
        else:
            judge = LLMJudge(build_adapter(ModelConfig.model_validate(cfg.judge["model"])), rubric)
        judgements = run_judge(judge, ex_map, p0)
        scored = [j for j in judgements if j["score"] is not None]
        by_id = {s["example_id"]: s for s in s0}
        agree = [((j["score"] >= 4) == bool(by_id[j["example_id"]]["passed"])) for j in scored]
        summary["judge"] = {"judge": judge.name, "rubric": rubric.name, "rubric_version": rubric.version,
                            "rubric_hash": rubric.hash, "n": len(judgements), "parse_errors": len(judgements) - len(scored),
                            "mean_score": float(np.mean([j["score"] for j in scored])) if scored else None,
                            "judge_pass_rate": float(np.mean([j["score"] >= 4 for j in scored])) if scored else None,
                            "agreement_with_reference_metrics": float(np.mean(agree)) if agree else None,
                            "human_calibration": "not yet measured - export the review queue and collect ratings"}

    previous_outputs = None
    if previous_run:
        prev = RunStore(base_dir / cfg.tracking.runs_dir).load(previous_run)
        previous_outputs = {p["example_id"]: p["output"] for p in prev["predictions"] if p.get("sample_index", 0) == 0}
    queue = build_queue(s0, judgements, ex_map, p0, previous_outputs)
    summary["review_queue"] = {"size": len(queue),
                               "by_reason": {r: sum(r in q["reasons"] for q in queue) for r in
                                             ("safety_sensitive", "metric_judge_disagreement", "low_judge_confidence",
                                              "changed_from_previous")}}
    errors = error_analysis(ex_map, s0, p0)

    lineage = {
        "run_id": run_id, "run_name": cfg.run_name, "experiment": cfg.tracking.experiment,
        "created_at": created.isoformat(timespec="seconds"),
        "model": {**adapter.describe(), "config": cfg.model.model_dump()},
        "dataset": {"name": manifest.name, "version": manifest.version, "sha256": manifest.sha256,
                    "num_examples_selected": len(examples), "splits": cfg.benchmark.splits, "tasks": cfg.benchmark.tasks},
        "prompt": {"name": prompt.name, "version": prompt.version, "hash": prompt.hash,
                   "file_sha256": sha256_file(base_dir / cfg.prompt)},
        "generation": config_dict["generation"], "runner": config_dict["runner"],
        "config_hash": config_hash, "fingerprint": fingerprint, "previous_run": previous_run,
        "environment": environment_info(),
        "outputs": {"predictions_sha256": _predictions_hash(preds), "num_predictions": len(preds)},
    }
    store = RunStore(base_dir / cfg.tracking.runs_dir)
    d = store.save(run_id, lineage, summary,
                   {"predictions": preds, "scores": scores, "judgements": judgements, "review_queue": queue},
                   {"errors": errors, "config": config_dict})
    if cfg.tracking.backend == "mlflow":
        mirror_to_mlflow(lineage, summary, d)
    return run_id
