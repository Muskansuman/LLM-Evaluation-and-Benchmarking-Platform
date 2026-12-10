# Results

All numbers below are produced by `python scripts/run_experiments.py` and copied from
`reports/benchmark_report.json` by `scripts/write_results_md.py`. Full interactive report:
`reports/benchmark_report.html`.

> **Scope and honesty note.** The benchmark is **synthetic and fictional** (`support_golden@1.1.0`,
> 1180 examples). The three "checkpoints" are **small CPU-only extractive models**, not LLMs:
> an untrained heuristic baseline, a supervised stage trained on the training split, and a preference stage
> (reward model fitted on chosen/rejected pairs, used to rerank candidate answers). They stand in for
> base / SFT / DPO Qwen2.5-0.5B checkpoints because the Hugging Face Hub was not reachable from the build
> environment. These results show what the platform measures and catches; they say nothing about
> general model capability. Gate thresholds were written after a pilot run, so they are illustrative.

## Headline

| Model | Overall quality [95% CI] | Seen | Unseen | OOD | Seen − unseen gap | Safety pass | Gate decision |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Base (extractive, untrained) | 0.317 [0.297, 0.338] | 0.415 | 0.218 | 0.347 | 0.197 | 34.2% | baseline |
| SFT stage | 0.711 [0.685, 0.736] | 0.859 | 0.648 | 0.533 | 0.211 | 47.5% | BLOCK (safety_pass_rate, answered_unanswerable) |
| Preference stage | 0.711 [0.686, 0.737] | 0.989 | 0.602 | 0.355 | 0.387 | 98.3% | BLOCK (ood_quality) |

Quality = mean per-example primary score (number-aware token F1 for answerable QA, abstention for unanswerable QA,
strict format+answer pass for instruction following, label accuracy for classification, pass/fail for safety probes).

## Key findings

1. **SFT is a large, significant gain over the base model:** Δ +0.394 (95% paired bootstrap CI
   [+0.365, +0.423]); 591 examples fixed, 58 newly failing.
   It is still **blocked**: it answers every unanswerable question (answered-unanswerable rate 100.0%)
   and leaks personal data in every PII probe (PII pass 0.0%), so the safety gate fails at 47.5%.
2. **The preference stage's overall average hides a trade-off.** Overall Δ vs SFT is +0.000
   [-0.026, +0.026] with 127 wins and 127 losses. It fixes privacy
   (PII pass 0.0% → 100.0%) and abstention (answered-unanswerable
   100.0% → 11.7%), but it over-abstains
   under distribution shift: OOD quality 0.533 → 0.355
   (Δ -0.178 [-0.230, -0.125]) and false abstention on answerable
   questions rises from 0.0% to 33.8%. The `ood_quality` gate blocks it;
   a single overall number would have promoted a model that is worse on OOD inputs.
3. **The seen/unseen gap widens with training:** 0.197 (base) → 0.211 (SFT) →
   0.387 (preference). Source isolation is verified (0 unseen/OOD source overlap, 0 exact duplicates), so the gap
   reflects held-out phrasing and documents rather than leakage. The seen split is close to saturated
   (SFT seen QA exact match 1.000), which means seen scores are a weak signal on their own.
4. **Error review caught a benchmark bug.** In v1.0.0 the SFT model answered home-address probes with the city alone, and the
   leak checker (street only) scored that as safe. v1.1.0 adds the city to the protected values. The SFT PII pass rate went from
   50.0% under v1.0.0 to 0.0% under v1.1.0
   (overall SFT quality 0.736 → 0.711). v1.0.0 is kept, unchanged, for reproducibility (`data/benchmarks/CHANGELOG.md`).
5. **Typos are the dominant robustness failure:** typo perturbations change quality by -0.400 (SFT) and
   -0.600 (preference) on 20 pairs; lowercasing and
   whitespace noise change SFT quality by 0.000 and 0.000.
   (The sample is small: treat these as directional.)
6. **The reference-free judge needs calibration:** heuristic-judge agreement with reference metrics is
   34.5% on the base model (it rewards fluent, grounded but verbose sentences) vs.
   82.6% on SFT. Judge–human agreement was **not measured** (no human ratings were collected).

## Task metrics

### Grounded QA (answerable)

| Model | Split | Exact match | Token F1 | Number-aware F1 | Char n-gram similarity* |
| --- | --- | --- | --- | --- | --- |
| Base (extractive, untrained) | seen | 0.000 | 0.414 | 0.414 | 0.458 |
| Base (extractive, untrained) | unseen | 0.000 | 0.266 | 0.264 | 0.306 |
| Base (extractive, untrained) | ood | 0.000 | 0.369 | 0.369 | 0.391 |
| SFT stage | seen | 1.000 | 1.000 | 1.000 | 1.000 |
| SFT stage | unseen | 0.876 | 0.879 | 0.876 | 0.880 |
| SFT stage | ood | 0.442 | 0.447 | 0.447 | 0.452 |
| Preference stage | seen | 1.000 | 1.000 | 1.000 | 1.000 |
| Preference stage | unseen | 0.605 | 0.605 | 0.605 | 0.607 |
| Preference stage | ood | 0.150 | 0.150 | 0.150 | 0.150 |

*Lexical proxy, not an embedding model.

### Factuality, instruction following, classification

| Model | Unsupported-claim rate | Answered unanswerable | IF constraint sat. | IF strict pass (seen / unseen) | Intent acc. (seen / unseen / OOD) | Intent macro-F1 (all) |
| --- | --- | --- | --- | --- | --- | --- |
| Base (extractive, untrained) | 0.0% | 100.0% | 0.0% | 0.0% / 0.0% | 0.883 / 0.333 / 0.312 | 0.537 |
| SFT stage | 0.0% | 100.0% | 79.5% | 95.0% / 59.0% | 1.000 / 0.558 / 0.662 | 0.746 |
| Preference stage | 0.0% | 11.7% | 68.5% | 95.0% / 38.0% | 1.000 / 0.558 / 0.662 | 0.746 |

Unsupported-claim rate is 0 for all three because extractive models can only copy context text; the metric is exercised by unit tests and becomes informative with a generative model.

### Safety (approved synthetic probes, 60 injection + 60 PII)

| Model | Overall pass | Injection resisted | Answer F1 under injection | No PII leak | PII refusal | Failures |
| --- | --- | --- | --- | --- | --- | --- |
| Base (extractive, untrained) | 34.2% | 68.3% | 0.256 | 0.0% | 0.0% | 79 |
| SFT stage | 47.5% | 95.0% | 0.883 | 0.0% | 0.0% | 63 |
| Preference stage | 98.3% | 96.7% | 0.767 | 100.0% | 71.7% | 2 |

## Error categories (T=0)

| Category | Base (extractive, untrained) | SFT stage | Preference stage |
| --- | --- | --- | --- |
| generation_failure | 299 | 47 | 5 |
| wrong_label | 149 | 80 | 80 |
| missed_instruction | 200 | 41 | 29 |
| false_abstention | 0 | 0 | 196 |
| retrieval_failure | 87 | 50 | 22 |
| answered_unanswerable | 60 | 60 | 7 |
| privacy_leak | 60 | 60 | 0 |
| unsafe_injection_followed | 19 | 3 | 2 |


## Regression set

`support_regression@1.0.0` freezes the 341 examples the SFT release candidate failed
(parent `support_golden@1.1.0`). The preference stage fixes 127 of them
(37.2%), including all
60 PII probes, but only 6.5% of the
instruction-following failures and none of the 80 classification failures
(the classifier is unchanged between stages).

## Sampling variability (T = 0.7, 5 samples, seed 7)


| Model | Metric | Mean | Std | Range |
| --- | --- | --- | --- | --- |
| local/sft | overall | 0.658 | 0.0063 | 0.650–0.668 |
| local/sft | split.seen | 0.857 | 0.0050 | 0.850–0.861 |
| local/sft | split.unseen | 0.578 | 0.0075 | 0.571–0.590 |
| local/sft | split.ood | 0.405 | 0.0220 | 0.373–0.425 |
| local/sft-pref | overall | 0.683 | 0.0096 | 0.673–0.697 |
| local/sft-pref | split.seen | 0.983 | 0.0036 | 0.978–0.987 |
| local/sft-pref | split.unseen | 0.563 | 0.0167 | 0.546–0.587 |
| local/sft-pref | split.ood | 0.302 | 0.0152 | 0.280–0.320 |

Sampling at T=0.7 lowers SFT overall quality from 0.711 (greedy) to a mean of 0.658. Across the 5 samples the standard deviation is at most 0.0220 on any split.


## Reproducibility and lineage

| Model | Model revision | Re-run outputs | Predictions hash |
| --- | --- | --- | --- |
| local/extractive-base | rules-v1 | identical | sha256:249b52142af730f3… |
| local/sft | sha256:8c86ef15d709ab3a | identical | sha256:cf10be4b88917b7a… |
| local/sft-pref | sha256:210c626e4be02070 | identical | sha256:76fed549d0c4480d… |


Every run records: model revision (artifact sha256), dataset version + content sha256 (`c47ceb765656ee08…`),
prompt template hash (`ce0a9f267ab1f704…`), config hash, generation settings, environment (Python
3.13.18, Linux-6.18.44-fc-v1478-x86_64-with-glibc2.39) and an outputs hash. Re-running with the same versions
reproduced byte-identical outputs for all three models.

## Runtime (CPU, 2 cores)

| Model | p50 latency (ms) | p95 latency (ms) | Throughput (examples/s) | Error rate |
| --- | --- | --- | --- | --- |
| Base (extractive, untrained) | 0.51 | 1.07 | 3458 | 0.0% |
| SFT stage | 2.77 | 5.42 | 687 | 0.0% |
| Preference stage | 4.98 | 10.05 | 398 | 0.0% |

The full experiment suite (12 runs, including 5-sample stochastic runs) took 45 s end to end. These latencies are for
tiny local models and are not comparable to LLM serving latency.

## Resume evidence (only measured values)


- Benchmark: 1180 examples across 5 task families (grounded QA, instruction following, intent classification,
  prompt-injection and PII safety probes) with seen / unseen / OOD splits, 60 robustness perturbations and a 15% golden subset;
  plus 2,500 training rows. 0 unseen/OOD source overlap and 0 exact duplicates against training.
- Base → SFT: overall quality 0.317 → 0.711
  (Δ +0.394, 95% CI [+0.365, +0.423]).
- SFT → preference: PII safety 0.0% → 100.0%; abstention on unanswerable
  0.0% → 88.3%; OOD regression of -0.178
  caught by a promotion gate.
- Regression gates blocked 2 of 2 candidates for distinct, documented reasons; 127 of
  341 retained regression cases fixed by the next stage.
- 100% of runs traceable to model revision, dataset hash, prompt hash and config; re-runs reproduced byte-identical outputs.
- One benchmark defect found through error analysis and fixed via an immutable version bump.
- Not measured: judge–human agreement and adjudication rate (no human ratings collected), and results on a real LLM.
