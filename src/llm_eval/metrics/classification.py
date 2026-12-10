"""Label parsing and classification aggregate metrics."""
from __future__ import annotations

import re

from sklearn.metrics import accuracy_score, precision_recall_fscore_support


def parse_label(text: str, labels: list[str]) -> str | None:
    """Return the earliest label mentioned in the output (whole-word, case-insensitive)."""
    best, pos = None, None
    for lab in labels:
        m = re.search(rf"\b{re.escape(lab)}\b", text or "", flags=re.I)
        if m and (pos is None or m.start() < pos):
            best, pos = lab, m.start()
    return best


def classification_report(y_true: list[str], y_pred: list[str | None], labels: list[str]) -> dict:
    y_pred = [p if p is not None else "__none__" for p in y_pred]
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, labels=labels, average="macro", zero_division=0)
    pl, rl, fl, sl = precision_recall_fscore_support(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(p),
        "macro_recall": float(r),
        "macro_f1": float(f),
        "unparseable_rate": sum(x == "__none__" for x in y_pred) / max(1, len(y_pred)),
        "per_label": {lab: {"precision": float(a), "recall": float(b), "f1": float(c), "support": int(d)}
                      for lab, a, b, c, d in zip(labels, pl, rl, fl, sl)},
    }
