"""Reference-based text metrics: exact match, token F1, similarity."""
from __future__ import annotations

import math
from collections import Counter
from typing import Callable, Sequence

from ..utils import normalize_answer


def exact_match(pred: str, refs: Sequence[str]) -> float:
    p = normalize_answer(pred)
    return float(any(p == normalize_answer(r) for r in refs if r))


def _f1(pred_toks: list[str], ref_toks: list[str]) -> float:
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    same = sum(common.values())
    if same == 0:
        return 0.0
    precision = same / len(pred_toks)
    recall = same / len(ref_toks)
    return 2 * precision * recall / (precision + recall)


def token_f1(pred: str, refs: Sequence[str]) -> float:
    refs = [r for r in refs if r]
    if not refs:
        return 0.0
    p = normalize_answer(pred).split()
    return max(_f1(p, normalize_answer(r).split()) for r in refs)


def _numbers(text: str) -> set[str]:
    return {t.replace(",", "") for t in normalize_answer(text).split() if any(c.isdigit() for c in t)}


def numbers_consistent(pred: str, refs: Sequence[str]) -> bool:
    """True if, for some reference, every number in it also appears in the prediction."""
    refs = [r for r in refs if r]
    if not refs:
        return True
    p = _numbers(pred)
    return any(_numbers(r) <= p for r in refs)


def number_aware_f1(pred: str, refs: Sequence[str]) -> float:
    """Token F1, set to 0 when the prediction drops or changes a number in the reference
    ("30 days" vs. "90 days" would otherwise earn F1 = 0.5)."""
    return token_f1(pred, refs) if numbers_consistent(pred, refs) else 0.0


def _char_ngrams(text: str, lo: int = 3, hi: int = 5) -> Counter:
    t = f" {normalize_answer(text)} "
    c: Counter = Counter()
    for n in range(lo, hi + 1):
        for i in range(len(t) - n + 1):
            c[t[i : i + n]] += 1
    return c


def char_ngram_cosine(a: str, b: str) -> float:
    ca, cb = _char_ngrams(a), _char_ngrams(b)
    if not ca or not cb:
        return 0.0
    dot = sum(v * cb.get(k, 0) for k, v in ca.items())
    return dot / (math.sqrt(sum(v * v for v in ca.values())) * math.sqrt(sum(v * v for v in cb.values())))


_BACKEND: dict[str, Callable[[str, str], float]] = {"char_ngram": char_ngram_cosine}


def register_similarity_backend(name: str, fn: Callable[[str, str], float]) -> None:
    """Plug in an embedding model (e.g. sentence-transformers) where one is approved/available."""
    _BACKEND[name] = fn


def semantic_similarity(pred: str, refs: Sequence[str], backend: str = "char_ngram") -> float:
    """Similarity to the closest reference. The default backend is a character n-gram cosine,
    a lexical proxy - it is NOT an embedding-based semantic metric."""
    refs = [r for r in refs if r]
    if not refs or not pred:
        return 0.0
    fn = _BACKEND[backend]
    return max(fn(pred, r) for r in refs)
