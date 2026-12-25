# What the paper needs that this repo does not yet contain

Checked against `humble-rlm`, `humble-rlm-results`, and `recursive-llm` (all local).
None of them contains the paper's implementation or its raw runs.

| Paper component | Status here | Where it differs or where it lives |
|---|---|---|
| Base RLM via `rlms` 0.1.3, Qwen3.5-35B-A3B root + Qwen3.5-2B worker on MLX | Missing | `humble-rlm` uses `recursive-llm` with GPT-5 through LiteLLM; the MLX Qwen configs in `humble-rlm-results` are for other conditions. |
| P(True) Yes/No probe on greedy draft, top-5 logprobs | Missing | `humble-rlm` has only a verbalized-confidence worker reply (`confidence.py`). |
| FLARE min-token-probability on draft | Missing | Only a config named `flare_rlm.yaml` (in `humble-rlm-results`) that uses a different sufficiency rule. |
| Semantic Entropy (10 samples, DeBERTa MNLI clustering, UNKNOWN cluster) | Missing | No MNLI or clustering code in any local repo. |
| Knee on distinct documents per turn, min 3 docs, theta 1.5-12 | Partial | `knee_ratio` extracted to `src/stopping_signals/knee.py`. The per-turn document tracking and Gate 2 wrapper are missing; `humble-rlm` counts relevant chunks, min 4 checkpoints, default rho 6. |
| Gate 2 draft probe and stopping rule (T >= 3, draft != UNKNOWN) | Missing | `humble-rlm/src/gate_rlm/gate.py` is a different (relevance-gated) loop. |
| Exact two-sided McNemar test | Extracted | `analysis/stats.py` (matches the paper's description). |
| Per-question raw results behind Tables III-IV (HotpotQA, BrowseComp-Plus) | Missing | Local result files are 10-row pilots or show 0.000 accuracy. |
| Pareto figure and architecture figure | In paper assets | `paper/` is not populated; figures are in `AAIML-template/images/`. |

Before the paper can cite this repo as reproducible, someone needs to write or recover the
four signal implementations and the Gate 2 loop, then run them. Without the raw per-question
outputs, the McNemar p-values in the paper cannot be checked.
