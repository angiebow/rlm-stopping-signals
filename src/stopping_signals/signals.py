"""Stopping-signal scores from the paper (Section III, signal adaptations).

All functions are pure: they take probabilities or samples and return scores. Model calls
live in ``mlx_client.py`` and ``rlm_driver.py``.
"""

from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Tuple

UNKNOWN = "UNKNOWN"


def is_unknown(draft: str) -> bool:
    """A draft that is empty or the literal UNKNOWN is never a candidate answer."""
    return draft.strip().strip(".").upper() in ("", UNKNOWN)


def ptrue_score(top_probs: Dict[str, float], generated: str, generated_prob: float) -> float:
    """P(True) score S_t from the top-5 probabilities of the first answer token.

    ``top_probs`` maps tokens to probabilities for the first position of the Yes/No reply.
    S_t = p(Yes) / (p(Yes) + p(No)), with a missing word counted as zero. If neither word is
    among the alternatives, fall back to the generated token: p if it is Yes, 1 - p if No,
    and 0.5 otherwise.
    """
    yes = _word_prob(top_probs, "Yes")
    no = _word_prob(top_probs, "No")
    if yes + no > 0:
        return yes / (yes + no)
    g = generated.strip().strip(".").capitalize()
    if g == "Yes":
        return generated_prob
    if g == "No":
        return 1.0 - generated_prob
    return 0.5


def _word_prob(top_probs: Dict[str, float], word: str) -> float:
    """Sum probability over surface variants of a word (e.g. 'Yes', ' Yes', 'yes')."""
    total = 0.0
    for tok, p in top_probs.items():
        if tok.strip().strip(".").lower() == word.lower():
            total += p
    return total


def flare_min_prob(token_probs: Sequence[float]) -> float:
    """FLARE confidence m_t: the lowest token probability in the draft.

    An empty draft gives 0.0, so it is never confident.
    """
    return min(token_probs) if token_probs else 0.0


def semantic_entropy(
    cluster_of: Sequence[int],
    weights: Sequence[float] | None = None,
) -> Tuple[float, float]:
    """Discrete and probability-weighted semantic entropy over sampled answers.

    ``cluster_of[i]`` is the semantic cluster index of sample i (from bidirectional
    entailment). SE_disc is the entropy of cluster frequencies. SE_w uses ``weights``
    (per-sample sequence probabilities, normalised), so each sample contributes its mass
    rather than a count. Entropies are in nats.
    """
    n = len(cluster_of)
    if n == 0:
        return 0.0, 0.0
    counts = Counter(cluster_of)
    se_disc = _entropy([c / n for c in counts.values()])
    if weights is None:
        return se_disc, se_disc
    if len(weights) != n:
        raise ValueError("weights must align with cluster_of")
    total = sum(weights)
    if total <= 0:
        return se_disc, se_disc
    mass: Dict[int, float] = {}
    for c, w in zip(cluster_of, weights):
        mass[c] = mass.get(c, 0.0) + w / total
    return se_disc, _entropy(list(mass.values()))


def _entropy(probs: Iterable[float]) -> float:
    return -sum(p * math.log(p) for p in probs if p > 0)


def distinct_docs_seen(per_turn_doc_ids: Sequence[Iterable[str]]) -> List[int]:
    """Cumulative count of distinct documents after each turn (n_t for t = 1..T)."""
    seen: set = set()
    out: List[int] = []
    for ids in per_turn_doc_ids:
        seen.update(ids)
        out.append(len(seen))
    return out
