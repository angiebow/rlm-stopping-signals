"""Bidirectional-entailment clustering for Semantic Entropy (Kuhn et al. 2023).

Requires an MNLI model. The paper uses DeBERTa-large (microsoft/deberta-large-mnli); that
model is not in the local Hugging Face cache, so it is downloaded on first use. The model
name is a config value so the choice is visible.
"""

from __future__ import annotations

from typing import Callable, List, Sequence

Entails = Callable[[str, str], bool]


def cluster(answers: Sequence[str], entails: Entails) -> List[int]:
    """Greedy clustering: two answers share a cluster if each entails the other.

    ``UNKNOWN`` samples form their own cluster, as the paper specifies.
    """
    reps: List[str] = []
    labels: List[int] = []
    for a in answers:
        if a.strip().upper() == "UNKNOWN":
            if "UNKNOWN" not in reps:
                reps.append("UNKNOWN")
            labels.append(reps.index("UNKNOWN"))
            continue
        for k, r in enumerate(reps):
            if r == "UNKNOWN":
                continue
            if entails(a, r) and entails(r, a):
                labels.append(k)
                break
        else:
            reps.append(a)
            labels.append(len(reps) - 1)
    return labels


def make_deberta_entails(model_name: str = "microsoft/deberta-large-mnli") -> Entails:
    """Build an entailment function from a Hugging Face MNLI model (lazy import)."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    entail_idx = [i for i, l in model.config.id2label.items() if l.lower().startswith("entail")][0]

    def entails(premise: str, hypothesis: str) -> bool:
        enc = tok(premise, hypothesis, return_tensors="pt", truncation=True)
        with torch.no_grad():
            pred = model(**enc).logits.argmax(-1).item()
        return pred == entail_idx

    return entails
