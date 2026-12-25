"""Answer correctness for HotpotQA-style short answers.

Assumption: the paper does not state its scorer in the draft, so this uses SQuAD-style
normalised exact match. Confirm before reporting. Change here changes every table.
"""

from __future__ import annotations

import re
import string


def normalise(s: str) -> str:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(prediction: str, gold_answers: list[str]) -> bool:
    p = normalise(prediction)
    return any(p == normalise(g) for g in gold_answers)
