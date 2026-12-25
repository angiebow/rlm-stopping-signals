"""Probe prompts and parsing, taken from the paper's signal adaptations.

A probe is appended to the root model's conversation history for turn t. Its messages are
never added to the trajectory, so the RLM's own run is unchanged.
"""

from __future__ import annotations

DRAFT_QUESTION = (
    "What is your current best answer to the original question, in a few words? "
    "If you have no candidate answer yet, reply with exactly UNKNOWN."
)
DRAFT_MAX_TOKENS = 48

PTRUE_QUESTION = (
    "Is this answer correct? Reply with exactly one word: Yes or No."
)

SE_SIDE_QUESTION = (
    "What is your best answer to the original question, in a few words? "
    "If you have no candidate answer, reply with exactly UNKNOWN."
)
SE_SAMPLES = 10
SE_SAMPLE_TEMPERATURE = 1.0
SE_DRAFT_TEMPERATURE = 0.1


def draft_messages(history: list[dict]) -> list[dict]:
    """History plus the draft side-query (not appended to the RLM trajectory)."""
    return list(history) + [{"role": "user", "content": DRAFT_QUESTION}]


def ptrue_messages(history: list[dict], draft: str) -> list[dict]:
    """History, the greedy draft as the assistant's answer, then the Yes/No question."""
    return list(history) + [
        {"role": "user", "content": DRAFT_QUESTION},
        {"role": "assistant", "content": draft},
        {"role": "user", "content": f"Your current best answer is: {draft}\n{PTRUE_QUESTION}"},
    ]


def se_messages(history: list[dict]) -> list[dict]:
    """History plus the side-query used for each of the M sampled answers."""
    return list(history) + [{"role": "user", "content": SE_SIDE_QUESTION}]
