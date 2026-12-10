"""Command-line interface: llm-eval <command> ..."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .utils import read_jsonl, write_jsonl


def _print(obj) -> None:
    print(json.dumps(obj, indent=2, default=str))


def cmd_dataset_validate(a) -> int:
    from .datasets.loader import validate_file

    rep = validate_file(a.path)
    _print(rep.to_dict())
    return 0 if rep.ok else 1


def cmd_dataset_publish(a) -> int:
    from .datasets.loader import publish_version

    m = publish_version(a.path, a.root, a.name, a.version, notes=a.notes or "", parent_version=a.parent)
    _print(m.model_dump())
    return 0


def cmd_dataset_leakage(a) -> int:
    from .datasets.leakage import check_leakage

    res = check_leakage(list(read_jsonl(a.train)), list(read_jsonl(a.eval)), a.threshold)
    _print({k: v for k, v in res.items() if k != "violations"} | {"num_violations": len(res["violations"]),
                                                                  "violations": res["violations"][:20]})
    return 0 if res["ok"] else 1


def cmd_run(a) -> int:
    from .pipeline import execute, load_run_config

    cfg = load_run_config(a.config)
    run_id = execute(cfg, previous_run=a.previous)
    print(run_id)
    return 0


def cmd_runs(a) -> int:
    from .registry.store import RunStore

    _print(RunStore(a.runs_dir).list())
    return 0


def cmd_compare(a) -> int:
    from .analysis.compare import compare_runs
    from .registry.store import RunStore

    st = RunStore(a.runs_dir)
    res = compare_runs(st.load(a.baseline), st.load(a.candidate))
    res.pop("newly_failing_ids", None)
    _print(res)
    return 0


def cmd_gate(a) -> int:
    from .analysis.gates import evaluate_gates, load_policy
    from .registry.store import RunStore

    st = RunStore(a.runs_dir)
    res = evaluate_gates(load_policy(a.policy), st.load(a.run_id), st.load(a.baseline) if a.baseline else None)
    _print(res)
    return 0 if res["decision"] == "PROMOTE" else 2


def cmd_report(a) -> int:
    from .reporting.report import render_html, render_json
    from .registry.store import RunStore

    st = RunStore(a.runs_dir)
    runs = [st.load(r) for r in a.run_id]
    out = render_html(runs) if a.format == "html" else render_json(runs)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(out)
        print(a.out)
    else:
        sys.stdout.write(out)
    return 0


def cmd_review_export(a) -> int:
    from .registry.store import RunStore

    q = RunStore(a.runs_dir).load(a.run_id)["review_queue"]
    n = write_jsonl(a.out, q[: a.limit] if a.limit else q)
    print(f"wrote {n} review items to {a.out}")
    return 0


def cmd_review_calibrate(a) -> int:
    from .human_review.review import adjudicate, calibrate
    from .registry.store import RunStore

    judgements = RunStore(a.runs_dir).load(a.run_id)["judgements"]
    human = adjudicate(list(read_jsonl(a.ratings)))
    res = calibrate(judgements, human)
    res["needs_adjudication"] = sorted(k for k, v in human.items() if v["status"] == "needs_adjudication")
    _print(res)
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="llm-eval", description="LLM evaluation and benchmarking platform")
    p.add_argument("--runs-dir", default="runs")
    sub = p.add_subparsers(dest="cmd", required=True)

    ds = sub.add_parser("dataset").add_subparsers(dest="dcmd", required=True)
    v = ds.add_parser("validate"); v.add_argument("--path", required=True); v.set_defaults(fn=cmd_dataset_validate)
    pb = ds.add_parser("publish")
    pb.add_argument("--path", required=True); pb.add_argument("--name", required=True); pb.add_argument("--version", required=True)
    pb.add_argument("--root", default="data/benchmarks"); pb.add_argument("--notes"); pb.add_argument("--parent")
    pb.set_defaults(fn=cmd_dataset_publish)
    lk = ds.add_parser("check-leakage")
    lk.add_argument("--train", required=True); lk.add_argument("--eval", required=True); lk.add_argument("--threshold", type=float, default=0.8)
    lk.set_defaults(fn=cmd_dataset_leakage)

    r = sub.add_parser("run"); r.add_argument("--config", required=True); r.add_argument("--previous"); r.set_defaults(fn=cmd_run)
    sub.add_parser("runs").set_defaults(fn=cmd_runs)
    c = sub.add_parser("compare"); c.add_argument("--baseline", required=True); c.add_argument("--candidate", required=True)
    c.set_defaults(fn=cmd_compare)
    g = sub.add_parser("gate"); g.add_argument("--run-id", required=True); g.add_argument("--policy", required=True)
    g.add_argument("--baseline"); g.set_defaults(fn=cmd_gate)
    rp = sub.add_parser("report"); rp.add_argument("--run-id", required=True, nargs="+")
    rp.add_argument("--format", choices=["html", "json"], default="html"); rp.add_argument("--out"); rp.set_defaults(fn=cmd_report)

    rv = sub.add_parser("review").add_subparsers(dest="rcmd", required=True)
    ex = rv.add_parser("export"); ex.add_argument("--run-id", required=True); ex.add_argument("--out", required=True)
    ex.add_argument("--limit", type=int); ex.set_defaults(fn=cmd_review_export)
    ca = rv.add_parser("calibrate"); ca.add_argument("--run-id", required=True); ca.add_argument("--ratings", required=True)
    ca.set_defaults(fn=cmd_review_calibrate)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
