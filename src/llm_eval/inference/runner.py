"""Inference runner: parallel execution with per-call timeouts, retries and rate-limit backoff.

Every prediction is keyed by (example_id, sample_index), so outputs can never be joined to
the wrong example regardless of completion order.
"""
from __future__ import annotations

import concurrent.futures as cf
import time
from typing import Callable

from ..schemas import GenerationConfig, Prediction, RunnerConfig
from .base import ModelAdapter, ModelInput, RateLimitError


def _call_with_timeout(pool: cf.ThreadPoolExecutor, fn: Callable, timeout_s: float):
    fut = pool.submit(fn)
    return fut.result(timeout=timeout_s)


def run_inference(
    adapter: ModelAdapter,
    inputs: list[ModelInput],
    gen: GenerationConfig,
    runner: RunnerConfig,
    run_id: str,
    progress: Callable[[int, int], None] | None = None,
) -> list[Prediction]:
    jobs = [(inp, s) for inp in inputs for s in range(gen.num_samples)]
    call_pool = cf.ThreadPoolExecutor(max_workers=max(2, runner.max_workers * 2), thread_name_prefix="call")

    def one(inp: ModelInput, sample_index: int) -> Prediction:
        attempts, last_err = 0, None
        t0 = time.perf_counter()
        while attempts <= runner.max_retries:
            attempts += 1
            t0 = time.perf_counter()
            try:
                g = _call_with_timeout(call_pool, lambda: adapter.generate(inp, gen, sample_index), runner.timeout_s)
                return Prediction(example_id=inp.example.example_id, run_id=run_id, output=g.text, error=None,
                                  latency_ms=(time.perf_counter() - t0) * 1000, input_tokens=g.input_tokens,
                                  output_tokens=g.output_tokens, attempts=attempts, sample_index=sample_index,
                                  metadata=g.metadata)
            except cf.TimeoutError:
                last_err = f"timeout after {runner.timeout_s}s"
            except RateLimitError as exc:
                last_err = f"rate_limited: {exc}"
                time.sleep(runner.retry_backoff_s * (2 ** (attempts - 1)))
            except Exception as exc:  # noqa: BLE001 - recorded per example, run continues
                last_err = f"{type(exc).__name__}: {exc}"
                time.sleep(runner.retry_backoff_s * 0.1)
        return Prediction(example_id=inp.example.example_id, run_id=run_id, output="", error=last_err,
                          latency_ms=(time.perf_counter() - t0) * 1000, input_tokens=0, output_tokens=0,
                          attempts=attempts, sample_index=sample_index)

    results: dict[tuple[str, int], Prediction] = {}
    try:
        with cf.ThreadPoolExecutor(max_workers=runner.max_workers, thread_name_prefix="ex") as pool:
            futs = {pool.submit(one, inp, s): (inp.example.example_id, s) for inp, s in jobs}
            for n, fut in enumerate(cf.as_completed(futs), 1):
                key = futs[fut]
                pred = fut.result()
                assert (pred.example_id, pred.sample_index) == key, "prediction/example join mismatch"
                results[key] = pred
                if progress:
                    progress(n, len(jobs))
    finally:
        call_pool.shutdown(wait=False, cancel_futures=True)
    return [results[(inp.example.example_id, s)] for inp, s in jobs]
