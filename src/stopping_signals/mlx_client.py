"""Minimal client for an OpenAI-compatible mlx_lm.server, with top-k log-probabilities.

Started as: mlx_lm.server --model <repo> --port <port>. The transport is injectable so the
parsing can be tested without a running server.
"""

from __future__ import annotations

import json
import math
import urllib.request
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

Transport = Callable[[str, dict], dict]


@dataclass
class TokenInfo:
    token: str
    prob: float
    top: Dict[str, float] = field(default_factory=dict)  # alternatives at this position


@dataclass
class Completion:
    text: str
    tokens: List[TokenInfo]
    completion_tokens: int


def _http_post(url: str, body: dict) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=1800) as resp:
        return json.loads(resp.read())


# The paper disables reasoning mode. Qwen3.5 thinks by default, so this is set on every request.
PAPER_EXTRA_BODY = {"chat_template_kwargs": {"enable_thinking": False}}


class MLXChat:
    def __init__(self, base_url: str, model: str, transport: Optional[Transport] = None,
                 extra_body: Optional[dict] = None):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.extra_body = dict(PAPER_EXTRA_BODY if extra_body is None else extra_body)
        self.transport = transport or (lambda url, body: _http_post(url, body))

    def complete(
        self,
        messages: List[dict],
        *,
        max_tokens: int,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_logprobs: int = 5,
        logprobs: bool = True,
    ) -> Completion:
        body = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "logprobs": logprobs,
            "top_logprobs": top_logprobs,
            **self.extra_body,
        }
        return parse_completion(self.transport(self.url, body))


def parse_completion(resp: dict) -> Completion:
    """Parse an OpenAI-style chat completion, with logprobs, into text and token probs."""
    choice = resp["choices"][0]
    text = choice["message"]["content"] or ""
    usage = resp.get("usage", {}) or {}
    toks: List[TokenInfo] = []
    lp = choice.get("logprobs") or {}
    for entry in lp.get("content") or []:
        top = {alt["token"]: math.exp(alt["logprob"]) for alt in entry.get("top_logprobs", [])}
        toks.append(TokenInfo(entry["token"], math.exp(entry["logprob"]), top))
    return Completion(text, toks, int(usage.get("completion_tokens", len(toks))))
