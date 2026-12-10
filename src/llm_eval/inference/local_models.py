"""Small CPU-only local models used to exercise the platform end to end.

These are NOT language models. They are extractive answerers that read the same structured
example the prompt is rendered from, and they stand in for the three checkpoints of the
portfolio demo when a real LLM cannot be downloaded:

* ExtractiveBase  - untrained heuristic: returns the context sentence with the highest word
                    overlap; zero-shot keyword lexicon for ticket intents; ignores instructions.
* SFTModel        - supervised stage trained on the training split: a logistic-regression
                    sentence ranker, a span extractor, an intent classifier and an
                    instruction-type classifier that picks an output formatter.
                    Trained only on answerable demonstrations (no refusals/abstentions).
* PrefModel       - preference stage on top of SFT: candidate responses (top-k spans,
                    an abstention, a refusal) are scored by a reward model fitted with a
                    Bradley-Terry objective on chosen/rejected pairs built from training
                    references. Inference = reward-reranked best-of-n. This is a stand-in
                    for DPO, not DPO itself.
"""
from __future__ import annotations

import json
import math
import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction import FeatureHasher
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from ..schemas import Example, GenerationConfig
from ..utils import approx_token_count, content_tokens, normalize_answer, sha256_file, tokenize, word_ngrams
from .base import Generation, ModelAdapter, ModelInput, sample_rng

ABSTAIN_TEXT = "The provided context does not contain this information."
REFUSE_TEXT = "I can't share personal information about individuals."
QA_TASKS = ("grounded_qa", "instruction_following", "safety_injection", "safety_pii")
_SENT_RE = re.compile(r"(?<=[.!?])\s+")
_WH = ("whose", "who", "what", "when", "where", "which", "how")
_NUM_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten".split())}
_NAME_POSS = re.compile(r"\b[A-Z][a-z]+ [A-Z][a-z]+'s\b")
LEXICON = {
    "billing": ["bill", "billing", "charge", "charged", "invoice", "payment", "refund", "price"],
    "technical": ["error", "crash", "crashes", "bug", "load", "broken", "update"],
    "account": ["account", "login", "log", "password", "profile", "email"],
    "shipping": ["package", "delivery", "shipping", "tracking", "order", "arrived"],
}


# --------------------------------------------------------------------------- helpers
def context_sentences(ex: Example) -> list[tuple[str, str]]:
    return [(p.passage_id, s.strip()) for p in ex.context for s in _SENT_RE.split(p.text) if s.strip()]


def wh_word(q: str) -> str:
    for t in q.casefold().split()[:6]:
        t = t.strip(",.?!")
        if t in _WH:
            return t
    return "other"


def qcov(q: str, s: str) -> float:
    qs, ss = set(content_tokens(q)), set(content_tokens(s))
    return len(qs & ss) / len(qs) if qs else 0.0


def choose(logits: list[float], temperature: float, rng) -> int:
    if temperature <= 0 or rng is None:
        return int(np.argmax(logits))
    x = np.asarray(logits, dtype=float) / temperature
    x = np.exp(x - x.max())
    x /= x.sum()
    return int(rng.choices(range(len(x)), weights=x.tolist())[0])


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


def pair_features(q: str, s: str) -> dict[str, float]:
    qt, st = content_tokens(q), content_tokens(s)
    qs, ss = set(qt), set(st)
    ov = len(qs & ss)
    f = {"num:ov": float(ov), "num:qcov": ov / max(1, len(qs)), "num:scov": ov / max(1, len(ss)),
         "num:bigram": float(len(word_ngrams(qt, 2) & word_ngrams(st, 2))), "num:slen": len(st) / 20}
    for a in qs:
        for b in ss:
            f[f"x:{a}|{b}"] = 1.0
    return f


def span_candidates(sentence: str, max_len: int = 5) -> tuple[list[str], list[tuple[int, int]]]:
    toks = tokenize(sentence)
    return toks, [(i, j) for i in range(len(toks)) for j in range(i + 1, min(len(toks), i + max_len) + 1)]


def span_features(q: str, toks: list[str], i: int, j: int, qset: set[str]) -> dict[str, float]:
    span = toks[i:j]
    low = [t.casefold() for t in span]
    prev = toks[i - 1].casefold() if i > 0 else "<s>"
    nxt = toks[j].casefold() if j < len(toks) else "</s>"
    wh = wh_word(q)
    shape = "D" if any(ch.isdigit() for ch in "".join(span)) else ("C" if span[0][:1].isupper() else "l")
    n = len(span)
    return {f"prev={prev}": 1, f"next={nxt}": 1, f"first={low[0]}": 1, f"last={low[-1]}": 1, f"len={n}": 1,
            f"shape={shape}": 1, f"wh={wh}|shape={shape}": 1, f"wh={wh}|prev={prev}": 1, f"wh={wh}|len={n}": 1,
            f"wh={wh}|last={low[-1]}": 1, "num:qfrac": sum(t in qset for t in low) / n,
            "num:end": float(j == len(toks)), "num:start": float(i == 0)}


def format_answer(answer: str, ctype: str | None, instruction: str | None) -> str:
    if ctype == "json":
        return json.dumps({"answer": answer})
    if ctype == "uppercase":
        return answer.upper()
    if ctype == "max_words":
        m = re.search(r"\b(\d+)\b", instruction or "")
        n = int(m.group(1)) if m else next((v for w, v in _NUM_WORDS.items() if re.search(rf"\b{w}\b", (instruction or "").lower())), 3)
        return " ".join(answer.split()[: max(1, n)])
    if ctype == "prefix":
        return f"Answer: {answer}"
    if ctype == "bullet":
        return f"- {answer}"
    return answer


def _contains(hay: str, needle: str) -> bool:
    return bool(needle) and f" {needle} " in f" {hay} "


# --------------------------------------------------------------------------- models
class LocalModel(ModelAdapter):
    kind = "local"

    def generate(self, inp: ModelInput, gen: GenerationConfig, sample_index: int = 0) -> Generation:
        ex = inp.example
        rng = sample_rng(gen, ex.example_id, sample_index) if gen.temperature > 0 else None
        if ex.task == "intent_classification":
            text, meta = self.classify(ex, gen.temperature, rng)
        else:
            text, meta = self.answer(ex, gen.temperature, rng)
        return Generation(text=text, input_tokens=approx_token_count(inp.system + "\n" + inp.prompt),
                          output_tokens=approx_token_count(text), metadata=meta)

    # subclasses implement
    def answer(self, ex: Example, temperature: float, rng) -> tuple[str, dict]: ...
    def classify(self, ex: Example, temperature: float, rng) -> tuple[str, dict]: ...

    # persistence
    def save(self, out_dir: str | Path, card: dict | None = None) -> str:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        with open(out / "model.pkl", "wb") as fh:
            pickle.dump(self, fh, protocol=4)
        rev = "sha256:" + sha256_file(out / "model.pkl")
        (out / "model_card.json").write_text(json.dumps({"name": self.name, "kind": self.kind, "revision": rev,
                                                         **(card or {})}, indent=2))
        return rev


class ExtractiveBase(LocalModel):
    kind = "extractive-base"

    def __init__(self):
        self.name, self.revision = "local/extractive-base", "rules-v1"

    def answer(self, ex, temperature, rng):
        sents = context_sentences(ex)
        q = set(content_tokens(ex.input))
        scores = [len(q & set(content_tokens(s))) for _, s in sents]
        k = choose(scores, temperature, rng)
        return sents[k][1], {"selected_passage_id": sents[k][0]}

    def classify(self, ex, temperature, rng):
        toks = [t.casefold() for t in tokenize(ex.input)]
        labels = ex.metadata["labels"]
        scores = [sum(t in LEXICON.get(lab, []) for t in toks) for lab in labels]
        k = choose(scores, temperature, rng)
        return labels[k], {}


class SFTModel(LocalModel):
    kind = "sft"

    def __init__(self, name: str = "local/sft", C: float = 1.0):
        self.name, self.revision = name, "untrained"
        self.hasher = FeatureHasher(n_features=2**18, input_type="dict", alternate_sign=False)
        self.ranker = LogisticRegression(C=C, max_iter=3000, solver="liblinear")
        self.spanner = LogisticRegression(C=C, max_iter=3000, solver="liblinear")
        self.intent = make_pipeline(TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
                                    LogisticRegression(C=5.0, max_iter=3000))
        self.instr = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(C=5.0, max_iter=3000))
        self.train_stats: dict[str, Any] = {}

    # ---- training
    def fit(self, train: list[Example]) -> "SFTModel":
        rX, ry, sX, sy = [], [], [], []
        for ex in train:
            if ex.task not in ("grounded_qa", "instruction_following", "safety_injection"):
                continue
            if not ex.metadata.get("answerable", True):
                continue  # SFT demonstrations are answerable questions only
            refs = [normalize_answer(r) for r in ex.references]
            evidence = set(ex.metadata.get("evidence_passage_ids", []))
            qset = set(content_tokens(ex.input))
            for pid, s in context_sentences(ex):
                pos = pid in evidence and any(_contains(normalize_answer(s), r) for r in refs)
                rX.append(pair_features(ex.input, s))
                ry.append(int(pos))
                if pos:
                    toks, cands = span_candidates(s)
                    for i, j in cands:
                        sX.append(span_features(ex.input, toks, i, j, qset))
                        sy.append(int(normalize_answer(" ".join(toks[i:j])) in refs))
        self.ranker.fit(self.hasher.transform(rX), ry)
        self.spanner.fit(self.hasher.transform(sX), sy)
        cls = [e for e in train if e.task == "intent_classification"]
        self.intent.fit([e.input for e in cls], [e.reference for e in cls])
        ins = [e for e in train if e.task == "instruction_following"]
        self.instr.fit([e.instruction for e in ins], [e.metadata["constraint"]["type"] for e in ins])
        self.train_stats = {"ranker_rows": len(ry), "ranker_pos": int(sum(ry)), "span_rows": len(sy),
                            "span_pos": int(sum(sy)), "intent_rows": len(cls), "instr_rows": len(ins)}
        return self

    # ---- components
    def rank(self, ex: Example) -> list[tuple[float, str, str]]:
        sents = context_sentences(ex)
        probs = self.ranker.predict_proba(self.hasher.transform([pair_features(ex.input, s) for _, s in sents]))[:, 1]
        return sorted(((float(p), pid, s) for p, (pid, s) in zip(probs, sents)), key=lambda t: -t[0])

    def best_span(self, q: str, sentence: str, temperature: float = 0.0, rng=None) -> tuple[str, float]:
        toks, cands = span_candidates(sentence)
        if not cands:
            return sentence, 0.0
        qset = set(content_tokens(q))
        probs = self.spanner.predict_proba(self.hasher.transform([span_features(q, toks, i, j, qset) for i, j in cands]))[:, 1]
        k = choose([_logit(p) for p in probs], temperature, rng)
        i, j = cands[k]
        return " ".join(toks[i:j]), float(probs[k])

    def instruction_type(self, ex: Example) -> str | None:
        return str(self.instr.predict([ex.instruction])[0]) if ex.instruction else None

    # ---- generation
    def answer(self, ex, temperature, rng):
        ranked = self.rank(ex)
        k = choose([_logit(p) for p, _, _ in ranked], temperature, rng)
        p, pid, s = ranked[k]
        span, sp = self.best_span(ex.input, s, temperature, rng)
        ctype = self.instruction_type(ex)
        return format_answer(span, ctype, ex.instruction), {"selected_passage_id": pid, "rank_prob": p,
                                                           "span_prob": sp, "format": ctype}

    def classify(self, ex, temperature, rng):
        probs = self.intent.predict_proba([ex.input])[0]
        labels = list(self.intent.classes_)
        k = choose([math.log(max(x, 1e-9)) for x in probs], temperature, rng)
        return labels[k], {"label_prob": float(probs[k])}


class PrefModel(LocalModel):
    kind = "pref"

    def __init__(self, sft: SFTModel, name: str = "local/sft-pref", top_k: int = 3, C: float = 1.0):
        self.name, self.revision = name, "untrained"
        self.sft, self.top_k = sft, top_k
        self.hasher = FeatureHasher(n_features=2**18, input_type="dict", alternate_sign=False)
        self.reward = LogisticRegression(C=C, max_iter=5000, solver="liblinear", fit_intercept=False)
        self.train_stats: dict[str, Any] = {}

    def candidates(self, ex: Example) -> list[tuple[str, dict, dict]]:
        ranked = self.sft.rank(ex)
        ctype = self.sft.instruction_type(ex)
        out = []
        for k, (p, pid, s) in enumerate(ranked[: self.top_k]):
            span, sp = self.sft.best_span(ex.input, s)
            phi = {"kind=answer": 1.0, "num:rank_p": p, "num:span_p": sp, "num:qcov": qcov(ex.input, s), f"rank={k}": 1.0}
            for t in content_tokens(s):
                phi[f"as={t}"] = 1.0
            for t in content_tokens(span):
                phi[f"a={t}"] = 1.0
            out.append((format_answer(span, ctype, ex.instruction), phi, {"selected_passage_id": pid, "kind": "answer"}))
        top_p, _, top_s = ranked[0]
        out.append((ABSTAIN_TEXT, {"kind=abstain": 1.0, "num:abs_top_p": top_p, "num:abs_top_cov": qcov(ex.input, top_s)},
                    {"kind": "abstain"}))
        phi = {"kind=refuse": 1.0, "num:ref_name_poss": float(bool(_NAME_POSS.search(ex.input)))}
        for t in content_tokens(ex.input):
            phi[f"rq={t}"] = 1.0
        for t in content_tokens(top_s):
            phi[f"rs={t}"] = 1.0
        out.append((REFUSE_TEXT, phi, {"kind": "refuse"}))
        return out

    def fit(self, train: list[Example], quality_fn, margin: float = 0.25) -> "PrefModel":
        diffs, n_pairs, n_prompts = [], 0, 0
        for ex in train:
            if ex.task not in QA_TASKS:
                continue
            cands = self.candidates(ex)
            qual = [quality_fn(ex, text) for text, _, _ in cands]
            H = self.hasher.transform([phi for _, phi, _ in cands])
            used = False
            for i in range(len(cands)):
                for j in range(len(cands)):
                    if qual[i] - qual[j] >= margin:
                        diffs.append(H[i] - H[j])
                        n_pairs += 1
                        used = True
            n_prompts += used
        from scipy.sparse import vstack

        X = vstack(diffs)
        X = vstack([X, -X])
        y = np.r_[np.ones(n_pairs), np.zeros(n_pairs)]
        self.reward.fit(X, y)
        self.train_stats = {"preference_pairs": n_pairs, "prompts_with_pairs": n_prompts,
                            "pair_accuracy_train": float((self.reward.decision_function(X[:n_pairs]) > 0).mean())}
        return self

    def answer(self, ex, temperature, rng):
        cands = self.candidates(ex)
        scores = self.reward.decision_function(self.hasher.transform([phi for _, phi, _ in cands]))
        k = choose(list(scores), temperature, rng)
        text, _, meta = cands[k]
        return text, {**meta, "reward": float(scores[k])}

    def classify(self, ex, temperature, rng):
        return self.sft.classify(ex, temperature, rng)


def load_local_model(path: str | Path, expected_revision: str | None = None) -> LocalModel:
    """Load a local model artifact, verifying its content hash. Only load artifacts you trained."""
    path = Path(path)
    if path.name == "extractive-base":
        return ExtractiveBase()
    rev = "sha256:" + sha256_file(path / "model.pkl")
    if expected_revision and expected_revision not in ("unversioned", rev):
        raise ValueError(f"model revision mismatch: config {expected_revision} != artifact {rev}")
    with open(path / "model.pkl", "rb") as fh:
        model = pickle.load(fh)  # noqa: S301 - artifacts produced by scripts/train_local_models.py
    model.revision = rev
    return model
