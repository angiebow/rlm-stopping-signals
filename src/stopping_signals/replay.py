"""Gate 2 stopping rule, replayed offline from per-turn logs.

Why replay is exact: probes never enter the trajectory. Before turn T the RLM has run
turns 1..T-1 exactly as it would with no rule. So the first turn where a rule fires in
a plain run is the turn a live run would stop at. One plain run per query therefore
supports every threshold, with no new model calls.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .knee import knee_ratio
from .signals import flare_min_prob, is_unknown

MIN_TURN = 3          # the rule can fire only at T >= 3 (paper, Section III)
KNEE_MIN_DOCS = 3     # the Knee signal needs at least three distinct documents


@dataclass
class TurnRecord:
    """Everything logged before one root turn T (1-indexed)."""

    turn: int
    draft: str = ""                    # greedy draft answer, or "UNKNOWN" (P(True), FLARE)
    draft_token_probs: List[float] = field(default_factory=list)  # for FLARE
    draft_correct: bool = False        # greedy draft scored against gold
    ptrue: Optional[float] = None      # S_t for P(True)
    se_draft: str = ""                 # low-temperature draft submitted by the SE rule
    se_draft_correct: bool = False
    se_disc: Optional[float] = None
    se_w: Optional[float] = None
    distinct_docs_cum: int = 0         # n_{T-1} after turns 1..T-1 (for Knee)
    tokens_cum: int = 0                # tokens spent in turns 1..T-1
    elapsed_cum: float = 0.0           # wall-clock seconds spent in turns 1..T-1


@dataclass
class PlainRun:
    """A run with no stopping rule, plus the probes logged before each turn."""

    qid: str
    answer: str                        # final answer of the plain run
    correct: bool
    turns: List[TurnRecord]
    docs_per_turn: List[int]           # cumulative distinct docs after each turn 1..N
    total_turns: int
    total_tokens: int
    total_elapsed: float


@dataclass
class Outcome:
    stopped: bool
    stop_turn: Optional[int]
    answer: str
    correct: bool
    turns: int
    tokens: int
    elapsed: float


def _passes(signal: str, theta: float, rec: TurnRecord, run: PlainRun, T: int) -> bool:
    if signal == "ptrue":
        return rec.ptrue is not None and rec.ptrue >= theta
    if signal == "flare":
        return bool(rec.draft_token_probs) and flare_min_prob(rec.draft_token_probs) >= theta
    if signal == "se":
        return rec.se_disc is not None and rec.se_disc <= theta
    if signal == "se_w":
        return rec.se_w is not None and rec.se_w <= theta
    if signal == "knee":
        # Trajectory of turns 1..T-1 only; the draft at T is not used by Knee.
        cum = run.docs_per_turn[: T - 1]
        if len(cum) < 1 or cum[-1] < KNEE_MIN_DOCS:
            return False
        rho, _ = knee_ratio(cum)
        return rho >= theta
    raise ValueError(f"unknown signal {signal!r}")


def replay(run: PlainRun, signal: str, theta: float) -> Outcome:
    """Apply the Gate 2 rule with (signal, theta) to a plain run.

    The rule fires at the first turn T >= 3 where the draft is not UNKNOWN and the signal
    passes theta. The answer is that draft, and the run has used T-1 turns. If the rule
    never fires, the outcome is the plain run's own answer.
    """
    by_turn = {r.turn: r for r in run.turns}
    for T in sorted(by_turn):
        if T < MIN_TURN:
            continue
        rec = by_turn[T]
        if signal in ("se", "se_w"):
            draft, correct = rec.se_draft, rec.se_draft_correct
        else:
            draft, correct = rec.draft, rec.draft_correct
        if is_unknown(draft):
            continue
        if _passes(signal, theta, rec, run, T):
            return Outcome(True, T, draft, correct, T - 1,
                           rec.tokens_cum, rec.elapsed_cum)
    return Outcome(False, None, run.answer, run.correct,
                   run.total_turns, run.total_tokens, run.total_elapsed)


def sweep(runs: List[PlainRun], signal: str, theta: float) -> List[Outcome]:
    return [replay(r, signal, theta) for r in runs]


def summarise(base: List[PlainRun], rule: List[Outcome]) -> Dict[str, float]:
    """Accuracy change and savings against the Base RLM over the same questions."""
    assert len(base) == len(rule)
    fixed = broke = 0
    base_correct = rule_correct = 0
    for b, r in zip(base, rule):
        base_correct += b.correct
        rule_correct += r.correct
        if r.correct and not b.correct:
            fixed += 1
        if b.correct and not r.correct:
            broke += 1
    n = len(base)
    base_turns = sum(b.total_turns for b in base)
    base_tokens = sum(b.total_tokens for b in base)
    base_time = sum(b.total_elapsed for b in base)
    rule_turns = sum(r.turns for r in rule)
    rule_tokens = sum(r.tokens for r in rule)
    rule_time = sum(r.elapsed for r in rule)

    def saved(a: float, b: float) -> float:
        return 0.0 if a == 0 else 1.0 - b / a

    return {
        "n": n,
        "base_acc": base_correct / n if n else 0.0,
        "rule_acc": rule_correct / n if n else 0.0,
        "delta_correct": rule_correct - base_correct,
        "delta_pp": 100.0 * (rule_correct - base_correct) / n if n else 0.0,
        "fixed": fixed,
        "broke": broke,
        "fired": sum(1 for r in rule if r.stopped),
        "turns_saved": saved(base_turns, rule_turns),
        "tokens_saved": saved(base_tokens, rule_tokens),
        "time_saved": saved(base_time, rule_time),
    }
