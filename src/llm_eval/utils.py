"""Shared helpers: hashing, JSONL IO, text normalisation and tokenisation."""
from __future__ import annotations

import hashlib
import json
import re
import string
from pathlib import Path
from typing import Any, Iterable, Iterator

STOPWORDS = frozenset(
    """a an the is are was were be been of for to in on at by with and or what
    which who whom whose when where how does do did can could should would will
    must may might this that these those it its i me my you your our we they
    their there here as from into about please s""".split()
)

_ARTICLES = re.compile(r"\b(a|an|the)\b", re.UNICODE)
_TOKEN_RE = re.compile(r"\$?\d[\d,]*(?:\.\d+)?|[^\W\d_][\w'-]*", re.UNICODE)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def stable_json(obj: Any) -> str:
    """Canonical JSON used for hashing configs and records."""
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def hash_obj(obj: Any) -> str:
    return sha256_text(stable_json(obj))


def read_jsonl(path: str | Path) -> Iterator[dict]:
    with open(path, encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError as exc:  # surfaced by dataset validation
                raise ValueError(f"{path}:{lineno}: malformed JSON ({exc.msg})") from exc


def write_jsonl(path: str | Path, rows: Iterable[dict]) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
            n += 1
    return n


def normalize_answer(text: str | None) -> str:
    """SQuAD-style normalisation plus hyphen handling and Unicode case folding."""
    if not text:
        return ""
    text = text.casefold().replace("-", " ")
    text = "".join(ch for ch in text if ch not in set(string.punctuation) or ch == "$")
    text = text.replace("$", "")
    text = _ARTICLES.sub(" ", text)
    return " ".join(text.split())


def tokenize(text: str) -> list[str]:
    """Surface tokens that keep currency/number forms like $1,200 intact."""
    return _TOKEN_RE.findall(text or "")


def content_tokens(text: str) -> list[str]:
    """Lower-cased non-stopword tokens with possessive 's removed."""
    out = []
    for w in tokenize(text):
        t = re.sub(r"'s$", "", w.casefold()).strip("'")
        if t and t not in STOPWORDS:
            out.append(t)
    return out


def approx_token_count(text: str) -> int:
    """Approximate token count for adapters without a tokenizer (regex words + punctuation)."""
    return len(re.findall(r"\w+|[^\w\s]", text or ""))


def word_ngrams(tokens: list[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i : i + n]) for i in range(max(0, len(tokens) - n + 1))}
