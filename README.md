# Benchmarking Runtime Stopping Signals for On-Device Recursive Language Models

Code for every experiment behind the paper *Benchmarking Runtime Stopping Signals for
On-Device Recursive Language Models*: the base RLM, the four stopping signals (P(True),
FLARE, Semantic Entropy, Knee), the Gate 2 stopping rule, the threshold sweep, and the
statistics.

**Status: every experiment is implemented and unit-tested, and the live pipeline was
smoke-tested end to end with a 0.8B model on 2 HotpotQA questions. No paper results are in
this repository.** The paper's numbers need the 35B root model, which is not cached on the
build machine (see "What is not verified" below).

## What is in the repository

| Path | Contents |
|---|---|
| `src/stopping_signals/signals.py` | Score functions: P(True), FLARE min-probability, semantic entropy (discrete and weighted), distinct-document counts, UNKNOWN check |
| `src/stopping_signals/knee.py` | Knee slope-ratio (Cormack & Grossman), used for the Knee signal |
| `src/stopping_signals/probes.py` | The probe prompts from the paper: draft, Yes/No self-evaluation, SE side-query |
| `src/stopping_signals/replay.py` | Gate 2 rule (T >= 3, non-UNKNOWN draft, signal passes theta). Replays a plain run for any (signal, theta). `summarise` gives accuracy change, fixed/broke, and savings |
| `src/stopping_signals/rlm_driver.py` | Live base RLM (`rlms` 0.1.3) that logs all probes before each root turn t >= 2, with no stopping |
| `src/stopping_signals/mlx_client.py` | Client for `mlx_lm.server` with top-5 log-probabilities; reasoning off |
| `src/stopping_signals/mnli.py` | Bidirectional-entailment clustering for Semantic Entropy (DeBERTa-large MNLI) |
| `src/stopping_signals/data.py` | HotpotQA Distractor (validation, 7,405) and BrowseComp-Plus loaders, with the card's de-obfuscation |
| `src/stopping_signals/scoring.py` | Answer correctness (normalised exact match, see Assumptions) |
| `analysis/stats.py` | Exact two-sided McNemar test |
| `experiments/run_plain.py` | Runs the base RLM over a dataset and writes one JSON line per question (resumable) |
| `experiments/sweep.py` | Replays all signals over their theta grids; writes the sweep, theta*, and baseline tables |
| `configs/experiment.json` | Paper settings, theta grids, and every assumption, marked |
| `tests/` | Unit tests for every module above (no models needed) |

## Reproducing the paper's pipeline

Requirements: Apple Silicon, `uv` or `pip`, and the `live` extra.

```bash
python3 -m venv .venv && .venv/bin/pip install -e ".[live,dev]"

# Two MLX servers: the root model and the worker model (reasoning is disabled per request).
.venv/bin/mlx_lm.server --model mlx-community/Qwen3.5-35B-A3B-4bit --port 8080 \
    --chat-template-args '{"enable_thinking":false}'
.venv/bin/mlx_lm.server --model mlx-community/Qwen3.5-2B-4bit --port 8081 \
    --chat-template-args '{"enable_thinking":false}'

# 1. Base RLM with probes logged (resumable)
.venv/bin/python experiments/run_plain.py --dataset hotpotqa \
    --root-url http://localhost:8080/v1 --root-model mlx-community/Qwen3.5-35B-A3B-4bit \
    --worker-url http://localhost:8081/v1 --worker-model mlx-community/Qwen3.5-2B-4bit \
    --out results/raw/hotpotqa_plain.jsonl

.venv/bin/python experiments/run_plain.py --dataset browsecomp \
    ... same flags ... --out results/raw/browsecomp_plain.jsonl

# 2. Sweep every signal and theta, pick theta*, and test it
.venv/bin/python experiments/sweep.py --dataset hotpotqa --runs results/raw/hotpotqa_plain.jsonl
.venv/bin/python experiments/sweep.py --dataset browsecomp --runs results/raw/browsecomp_plain.jsonl
```

Outputs land in `results/tables/`: `*_baseline.csv` (Base RLM, paper Table II),
`*_sweep.csv` (every signal and theta), and `*_theta_star.csv` (paper Tables III-IV).

Run the tests with `.venv/bin/python -m pytest -q`.