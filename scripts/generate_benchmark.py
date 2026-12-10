"""Generate the synthetic benchmark + training data, publish an immutable version, check leakage.

Usage: python scripts/generate_benchmark.py [--seed 13] [--version 1.0.0]
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_eval.datasets.leakage import check_leakage  # noqa: E402
from llm_eval.datasets.loader import publish_version, validate_file  # noqa: E402
from llm_eval.datasets.synthetic import Generator  # noqa: E402
from llm_eval.utils import write_jsonl  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=13)
    ap.add_argument("--version", default="1.0.0")
    ap.add_argument("--name", default="support_golden")
    args = ap.parse_args()

    gen = Generator(seed=args.seed, version=args.version, name=args.name)
    train, ev = gen.build()

    train_path = ROOT / "data" / "train" / f"train-{args.version}.jsonl"
    write_jsonl(train_path, train)
    trep = validate_file(train_path)
    print("train:", json.dumps(trep.to_dict()["task_counts"]), "ok" if trep.ok else trep.errors[:3])

    with tempfile.TemporaryDirectory() as tmp:
        tmp_eval = Path(tmp) / "eval.jsonl"
        write_jsonl(tmp_eval, ev)
        manifest = publish_version(
            tmp_eval, ROOT / "data" / "benchmarks", args.name, args.version,
            generator={"script": "scripts/generate_benchmark.py", "seed": args.seed,
                       "train_file": str(train_path.relative_to(ROOT))},
            notes="Synthetic, fictional benchmark. 'golden' tag = template-verified, NOT human-reviewed.",
        )
    print("published", manifest.name, manifest.version, manifest.num_examples, manifest.split_counts, manifest.task_counts)

    leak = check_leakage(train, ev)
    out = ROOT / "data" / "benchmarks" / args.name / args.version / "leakage_report.json"
    out.write_text(json.dumps(leak, indent=2))
    print("leakage ok:", leak["ok"], json.dumps(leak["per_split"]))
    return 0 if leak["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
