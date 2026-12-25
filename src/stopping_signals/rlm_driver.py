"""Live driver: the base RLM (rlms 0.1.3) with per-turn probes logged, no stopping.

One plain run per question records every probe the paper needs at each root turn t >= 2.
``replay.py`` then applies any (signal, theta) offline. Requires the ``live`` extra
(rlms==0.1.3, a running mlx_lm.server for the root model and one for the worker).

Probe conditioning: each probe sees the root model's own message history before turn t,
as the paper specifies. Probe messages are never added to that history.

Token and time accounting: only root turns count. Probe calls are excluded, matching the
paper's note that its savings are upper bounds.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional

from . import probes
from .mlx_client import Completion, MLXChat
from .mnli import cluster
from .replay import PlainRun, TurnRecord
from .scoring import exact_match
from .signals import distinct_docs_seen, flare_min_prob, is_unknown, ptrue_score, semantic_entropy


@dataclass
class QueryInput:
    qid: str
    context: str                 # loaded into the REPL as a variable, not the prompt
    question: str
    gold: List[str]
    candidate_doc_ids: List[str]  # documents whose surfacing in REPL output is counted


# mlx_lm.server ignores the key, but the OpenAI SDK refuses to start without one.
LOCAL_API_KEY = "not-needed"


def _seq_prob(c: Completion) -> float:
    return math.exp(sum(math.log(max(t.prob, 1e-12)) for t in c.tokens))


def _usage_tokens(lm_handler) -> int:
    """Input + output tokens across root and worker clients (the handler aggregates both)."""
    total = 0
    for m in lm_handler.get_usage_summary().model_usage_summaries.values():
        total += m.total_input_tokens + m.total_output_tokens
    return total


def build_rlm(
    *,
    root_url: str,
    root_model: str,
    worker_url: str,
    worker_model: str,
    max_iterations: int = 20,
    max_timeout: float = 1800.0,
    sampling: Optional[Dict] = None,
    entails=None,
    **kwargs,
):
    """Create the recording RLM. Imports rlms lazily so the pure modules stay importable."""
    cls = _make_class()
    return cls(
        root_url=root_url, root_model=root_model, worker_url=worker_url,
        worker_model=worker_model, max_iterations=max_iterations,
        max_timeout=max_timeout, sampling=sampling or {}, entails=entails, **kwargs,
    )


def _make_class():
    """Build the RLM subclass. Deferred so the pure modules do not import rlms."""
    from rlm import RLM

    class RecordingRLM(RLM):  # type: ignore[misc]
        def __init__(self, *, root_url, root_model, worker_url, worker_model,
                     max_iterations, max_timeout, sampling, entails, **kwargs):
            super().__init__(
                backend="openai",
                backend_kwargs={"model_name": root_model, "base_url": root_url,
                                "api_key": LOCAL_API_KEY,
                                "sampling_args": sampling.get("root", {})},
                other_backends=["openai"],
                other_backend_kwargs=[{"model_name": worker_model, "base_url": worker_url,
                                       "api_key": LOCAL_API_KEY,
                                       "sampling_args": sampling.get("worker", {})}],
                max_depth=1,
                max_iterations=max_iterations,
                max_timeout=max_timeout,
                **kwargs,
            )
            self.probe_chat = MLXChat(root_url, root_model)  # reasoning off, as in the paper
            self.entails = entails
            self._turns: List[TurnRecord] = []
            self._turn_tokens: List[int] = []
            self._turn_time: List[float] = []
            self._seen_docs: set = set()
            self._docs_after: List[int] = []
            self._q: Optional[QueryInput] = None

        def run_query(self, q: QueryInput) -> PlainRun:
            self._q = q
            self._turns, self._turn_tokens, self._turn_time = [], [], []
            self._seen_docs, self._docs_after = set(), []
            result = self.completion(prompt=q.context, root_prompt=q.question)
            answer = (result.response or "").strip()
            cum_tokens, cum_time = 0, 0.0
            for rec, tok, dt in zip(self._turns, self._turn_tokens, self._turn_time):
                rec.tokens_cum = cum_tokens
                rec.elapsed_cum = cum_time
                cum_tokens += tok
                cum_time += dt
            return PlainRun(
                qid=q.qid, answer=answer, correct=exact_match(answer, q.gold),
                turns=self._turns, docs_per_turn=self._docs_after,
                total_turns=len(self._turns), total_tokens=sum(self._turn_tokens),
                total_elapsed=sum(self._turn_time),
            )

        def _completion_turn(self, prompt, lm_handler, environment):
            q = self._q
            t = len(self._turns) + 1
            rec = TurnRecord(turn=t)
            if t >= 2 and q is not None:
                self._probe(rec, prompt, q)
            # Root turn: only this part counts toward tokens and time.
            tok0 = _usage_tokens(lm_handler)
            t0 = time.perf_counter()
            it = super()._completion_turn(prompt=prompt, lm_handler=lm_handler,
                                          environment=environment)
            self._turn_time.append(time.perf_counter() - t0)
            self._turn_tokens.append(_usage_tokens(lm_handler) - tok0)
            repl_log = "\n".join(cb.result.stdout or "" for cb in it.code_blocks)
            if q is not None:
                for d in q.candidate_doc_ids:
                    if d and d in repl_log:
                        self._seen_docs.add(d)
            self._docs_after.append(len(self._seen_docs))
            self._turns.append(rec)
            return it

        def _probe(self, rec: TurnRecord, history, q: QueryInput) -> None:
            hist = list(history) if not isinstance(history, str) else [
                {"role": "user", "content": history}]
            # Greedy draft (P(True), FLARE).
            d = self.probe_chat.complete(probes.draft_messages(hist),
                                         max_tokens=probes.DRAFT_MAX_TOKENS, temperature=0.0)
            rec.draft = d.text.strip()
            rec.draft_token_probs = [t.prob for t in d.tokens]
            rec.draft_correct = (not is_unknown(rec.draft)) and exact_match(rec.draft, q.gold)
            if not is_unknown(rec.draft):
                pt = self.probe_chat.complete(probes.ptrue_messages(hist, rec.draft),
                                              max_tokens=1, temperature=0.0, top_logprobs=5)
                first = pt.tokens[0]
                rec.ptrue = ptrue_score(first.top, first.token, first.prob)
            # Semantic Entropy: 10 samples at T=1.0 plus a T=0.1 draft.
            samples = [self.probe_chat.complete(probes.se_messages(hist),
                                                max_tokens=probes.DRAFT_MAX_TOKENS,
                                                temperature=probes.SE_SAMPLE_TEMPERATURE)
                       for _ in range(probes.SE_SAMPLES)]
            texts = [s.text.strip() for s in samples]
            weights = [_seq_prob(s) for s in samples]
            if self.entails is not None:
                labels = cluster(texts, self.entails)
                rec.se_disc, rec.se_w = semantic_entropy(labels, weights)
            low = self.probe_chat.complete(probes.se_messages(hist),
                                           max_tokens=probes.DRAFT_MAX_TOKENS,
                                           temperature=probes.SE_DRAFT_TEMPERATURE)
            rec.se_draft = low.text.strip()
            rec.se_draft_correct = (not is_unknown(rec.se_draft)) and exact_match(rec.se_draft, q.gold)

    return RecordingRLM
