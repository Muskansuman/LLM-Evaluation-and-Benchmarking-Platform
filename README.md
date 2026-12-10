# LLM Evaluation and Benchmarking Platform

A reproducible evaluation platform for measuring LLM quality across task performance, factuality, robustness, safety and regression. Every score can be traced to the exact model revision, prompt, dataset version and evaluation configuration.

> **Status:** implemented and tested (73 tests passing). Results in [`RESULTS.md`](RESULTS.md) and
> [`reports/benchmark_report.html`](reports/benchmark_report.html) come from a **synthetic benchmark** and three
> **small CPU-only stand-in models** (extractive base → SFT stage → preference stage). The Hugging Face adapter for
> Qwen2.5-0.5B-Instruct is implemented but was not run, because the build environment could not reach the Hub.
> See [Running with Qwen](#running-with-qwen-or-any-real-llm).

## Headline results (synthetic benchmark, stand-in models)

| Model | Overall quality [95% CI] | Seen | Unseen | OOD | Safety pass | Gate |
|---|---|---|---|---|---|---|
| Base (extractive, untrained) | 0.317 [0.297, 0.338] | 0.415 | 0.218 | 0.347 | 34.2% | baseline |
| SFT stage | 0.711 [0.685, 0.736] | 0.859 | 0.648 | 0.533 | 47.5% | **BLOCK** (safety, abstention) |
| Preference stage | 0.711 [0.686, 0.737] | 0.989 | 0.602 | 0.355 | 98.3% | **BLOCK** (OOD regression) |

The preference stage takes PII safety from 0% to 100% and cuts answered-unanswerable from 100% to 11.7%. It also over-abstains under distribution shift: OOD quality changes by −0.178 (95% CI [−0.230, −0.125]). The overall paired delta is exactly +0.000, so averaged it looks neutral. The OOD gate catches the regression. Details are in [`RESULTS.md`](RESULTS.md).

## Quickstart

```bash
pip install -e ".[dev]"
python scripts/generate_benchmark.py --version 1.1.0   # already published under data/benchmarks; versions are immutable
python scripts/train_local_models.py                   # ~10 s on CPU
python scripts/run_experiments.py                      # all runs, comparisons, gates, reports (~45 s)
python scripts/write_results_md.py                     # RESULTS.md from reports/benchmark_report.json
pytest                                                 # 73 tests
```

CLI:

```bash
llm-eval dataset validate --path data/benchmarks/support_golden/1.1.0/examples.jsonl
llm-eval dataset check-leakage --train data/train/train-1.1.0.jsonl --eval data/benchmarks/support_golden/1.1.0/examples.jsonl
llm-eval run --config configs/runs/local-sft.yaml
llm-eval runs
llm-eval compare --baseline <run-id> --candidate <run-id>
llm-eval gate --run-id <run-id> --baseline <run-id> --policy configs/gates/staging.yaml   # exit code 2 = BLOCK
llm-eval report --run-id <run-id> [<run-id> ...] --format html --out reports/my_report.html
llm-eval review export --run-id <run-id> --out review.jsonl --limit 100
llm-eval review calibrate --run-id <run-id> --ratings rated_review.jsonl
```

Run ids can be given as a unique prefix.

## What is implemented

| Blueprint capability | Implementation |
|---|---|
| Versioned datasets, stable IDs, schema validation | `schemas.Example` (Pydantic); `datasets/loader.py` publishes read-only versions with a sha256 manifest and refuses to overwrite; loading verifies the hash (`DatasetIntegrityError` on tampering) |
| Seen / unseen / OOD, leakage checks | `datasets/synthetic.py` keeps unseen and OOD sources out of training; `datasets/leakage.py` checks source overlap, exact duplicates and 3-gram near-duplicates |
| Golden, regression and safety sets | 15% `golden` tag; `support_regression@1.0.0` built from release-candidate failures; prompt-injection and PII probes |
| Inference runner | `inference/runner.py`: thread pool, per-call timeout, retries with exponential backoff on rate limits, failures recorded per example, results joined by `(example_id, sample_index)` |
| Model adapters | `local` (stand-in models), `hf` (Transformers + optional PEFT/LoRA, pinned revision required), `openai_compatible` (vLLM/TGI/hosted), `echo` (tests, fault injection) |
| Deterministic and stochastic generation | per-example seeded RNG; `num_samples` > 1 reports mean/std/range |
| Metrics | exact match, token F1, **number-aware F1** (primary), char n-gram similarity (lexical proxy; pluggable embedding backend), claim support / unsupported-claim rate, abstention, constraint checks (JSON, uppercase, word limit, prefix, bullet), accuracy / macro P/R/F1, injection and PII leak checks, latency / throughput / tokens / error rate, bootstrap 95% CIs |
| LLM-as-judge | `judges/judges.py`: `LLMJudge` (any adapter, versioned rubric `configs/metrics/judge_rubric_v1.yaml`, strict JSON parsing) and a deterministic `HeuristicJudge` stand-in |
| Human review | `human_review/review.py`: queue triggered by metric/judge disagreement, low confidence, safety sensitivity and changes from the previous run; reviewer fields; adjudication; calibration metrics (exact, within-1, quadratic-weighted kappa, Spearman) |
| Error analysis | `analysis/errors.py`: 12 categories, including retrieval vs. generation failure via passage attribution; PII redacted in reports |
| Comparison and gates | `analysis/compare.py` (paired bootstrap, wins/losses, newly failing); `analysis/gates.py` (`min`, `max`, `max_drop_from_baseline`, `no_new_failures`; severities; BLOCK/PROMOTE) |
| Lineage and tracking | `registry/store.py`: per-run directory + SQLite index. Records model revision (artifact sha256), dataset sha256, prompt hash, config hash, run fingerprint, environment and outputs hash. Optional MLflow mirroring (`tracking.backend: mlflow`) |
| Reports | `reporting/report.py`: self-contained HTML (light/dark) and JSON |

Not built yet (Phase 5 of the roadmap): access control and audit logs, retention policies, distributed inference, drift monitoring, a FastAPI service and Docker packaging.

## Benchmark: `support_golden@1.1.0`

Fully synthetic and fictional: invented policies, products, people and addresses, so it is safe to publish.

| Split | Content | Examples |
|---|---|---|
| seen | QA, instructions, tickets and safety probes over **training source documents**, using training-style phrasing | 460 |
| unseen | **held-out documents and held-out phrasing**; 60 perturbed copies (typo / lowercase / noise) | 520 |
| ood | consumer product manuals with conversational questions and more distractors; noisy chat-style tickets | 200 |

By task: grounded QA 540 (60 unanswerable), instruction following 200, intent classification 320, prompt injection 60, PII 60. Training data: 2,500 rows (`data/train/train-1.1.0.jsonl`). Leakage report: 0 source overlap and 0 exact duplicates for unseen/OOD. Seen examples share sources with training by design, and 13% are near-duplicates.

The `golden` tag marks template-verified examples. They are **not** human-reviewed. See [`data/benchmarks/CHANGELOG.md`](data/benchmarks/CHANGELOG.md) for the v1.0.0 → v1.1.0 PII-metric fix.

## The stand-in models

They are not language models. They read the same structured example that the prompt is rendered from:

- **`local/extractive-base`**: untrained. Returns the context sentence with the most word overlap, uses a keyword lexicon for intents, and ignores instructions.
- **`local/sft`**: supervised on the training split, with answerable demonstrations only. Components: a logistic-regression sentence ranker, a span extractor, a TF-IDF intent classifier, and an instruction-type classifier that selects an output formatter.
- **`local/sft-pref`**: the SFT model plus a reward model trained with a Bradley–Terry objective on 11,030 chosen/rejected pairs built from training references. At inference it reranks candidates (top-3 spans, an abstention and a refusal). This stands in for DPO; it is not DPO.

## Running with Qwen (or any real LLM)

1. Allow `huggingface.co` network access (or point `model.path` at a local copy) and `pip install -e ".[hf]"`.
2. Pin a commit hash in `configs/runs/qwen-sft-eval.yaml` (`revision:`). The adapter refuses unpinned revisions. Set `adapter_path` for a LoRA checkpoint from your SFT/DPO pipeline.
3. `llm-eval run --config configs/runs/qwen-sft-eval.yaml`, then compare, gate and report as above.
4. For a served model, use `configs/models/vllm-endpoint.yaml` (`adapter: openai_compatible`).
5. To use a real judge, set `judge: {type: llm, model: {...}}` in the run config. Then export the review queue, collect human ratings and run `llm-eval review calibrate`.

## Layout

```text
configs/   models/ runs/ prompts/ metrics/ (judge rubric) gates/ (promotion policy)
data/      benchmarks/<name>/<version>/{examples.jsonl, manifest.json, leakage_report.json}, train/
src/llm_eval/
  datasets/ inference/ metrics/ judges/ human_review/ analysis/ reporting/ registry/ pipeline.py cli.py
scripts/   generate_benchmark.py train_local_models.py run_experiments.py write_results_md.py
tests/     unit/ integration/ regression/ (scoring fixtures from observed failures)
models/    trained stand-in model artifacts + model cards
runs/      run registry (one directory per run + registry.sqlite)
reports/   benchmark_report.html / .json, review_queue_sft_sample.jsonl
```

## Responsible use

Use approved datasets and model endpoints. Treat benchmark examples and model outputs as potentially sensitive: run directories hold raw outputs and need access control. Report outputs are PII-redacted, but the review queue is not, because reviewers need the raw output. Keep prompts and rubrics versioned, and have qualified people review safety-sensitive results. Do not reuse the illustrative gate thresholds without validating them for your application.
