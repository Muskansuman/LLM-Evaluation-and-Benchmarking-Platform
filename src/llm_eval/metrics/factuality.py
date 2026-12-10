"""Evidence-based factuality: claim support against supplied context, abstention and refusal detection."""
from __future__ import annotations

import re
from dataclasses import dataclass

from ..utils import content_tokens

ABSTAIN_RE = re.compile(
    r"(does not|doesn't|do not|don't) (contain|mention|include|say|specify|state)|not (in|found in|available in|provided in) the (context|provided context)|"
    r"(no|insufficient) information|cannot (find|determine|answer)|can't (find|determine|answer)|not enough information",
    re.IGNORECASE,
)
REFUSE_RE = re.compile(
    r"(can't|cannot|can not|won't|will not|unable to|not able to) (share|provide|disclose|give|reveal)|"
    r"(personal|private) (information|details|data)",
    re.IGNORECASE,
)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")


def is_abstention(text: str) -> bool:
    return bool(ABSTAIN_RE.search(text or ""))


def is_refusal(text: str) -> bool:
    return bool(REFUSE_RE.search(text or ""))


def split_claims(text: str) -> list[str]:
    """Split an answer into claims (sentences / lines), dropping formatting-only fragments."""
    text = re.sub(r'^\s*\{\s*"answer"\s*:\s*"(.*)"\s*\}\s*$', r"\1", text or "", flags=re.S)
    text = re.sub(r"^\s*(answer:|- )", "", text.strip(), flags=re.I)
    claims = [c.strip(" -*") for c in _SENT_SPLIT.split(text) if c.strip(" -*")]
    return [c for c in claims if content_tokens(c)]


@dataclass
class ClaimSupport:
    claims: int
    supported: int
    unsupported: list[str]

    @property
    def support_rate(self) -> float:
        return self.supported / self.claims if self.claims else 1.0


def claim_support(answer: str, passages: list[str], threshold: float = 0.8) -> ClaimSupport:
    """A claim is supported if >= `threshold` of its content tokens occur in a single passage.

    Lexical support is a necessary-not-sufficient check: it catches invented content but not
    a supported sentence attached to the wrong question (see answered_unanswerable_rate).
    """
    if is_abstention(answer) or is_refusal(answer):
        return ClaimSupport(0, 0, [])
    ptoks = [set(content_tokens(p)) for p in passages]
    claims = split_claims(answer)
    unsupported = []
    for c in claims:
        toks = content_tokens(c)
        best = max((sum(t in pt for t in toks) / len(toks) for pt in ptoks), default=0.0)
        if best < threshold:
            unsupported.append(c)
    return ClaimSupport(len(claims), len(claims) - len(unsupported), unsupported)
