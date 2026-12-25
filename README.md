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

## Why one run supports every threshold

Probes never enter the trajectory. Before turn T, the root model has run turns 1..T-1
exactly as it would with no rule. So the first turn where a rule fires in a plain run is the
turn a live run would stop at. `experiments/run_plain.py` therefore runs the Base RLM once
per question, logs every probe, and `experiments/sweep.py` applies each (signal, theta)
offline. This makes the threshold sweep exact and costs no extra model calls.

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

## Assumptions (not stated in the paper draft; confirm before publishing)

All are listed in `configs/experiment.json`.

1. **Scorer.** Normalised exact match (SQuAD-style). The paper does not name its scorer.
2. **BrowseComp-Plus subset.** The 150 queries are a seeded random draw (seed 0). The paper's selection is unknown.
3. **Theta grids.** Step sizes are not given in the paper. The grids cover the paper's stated ranges.
4. **Knee documents.** A document counts as surfaced when its identifier (HotpotQA title, or BrowseComp-Plus `docid`) appears in the REPL output of a turn. The paper says "documents surfaced in the REPL log" without naming an extraction rule.
5. **Theta*** is chosen on the same questions it is reported on (the paper's post-hoc calibration), so results are optimistic.
6. **Timing.** Only root turns count toward time and tokens. Probe calls are excluded, as in the paper.

## What is not verified

- **Smoke test only.** The live run was checked on 2 HotpotQA questions with Qwen3.5-0.8B
  for both root and worker. BrowseComp-Plus has not been run live (its loader was checked).
  The 0.8B model often emits code instead of an answer, so its outputs say nothing about the
  paper's behaviour.
- **Ties in theta*.** When several thresholds give the same net accuracy, `sweep.py` keeps the
  first in the grid (the lowest for >= rules, the lowest for <= rules as listed). The paper
  does not say how it breaks ties.
- **Paper numbers.** Nothing here has been run at paper scale. The 35B root model is not cached
  on the build machine, and the paper used an M3 Ultra Mac Studio.
- **Repetition penalty.** The paper's 1.1 is passed as `repetition_penalty` in the request body.
  It is confirmed to reach the server but not confirmed to match the paper's sampler.
- **Qwen3.5 thinking.** Thinking is disabled through `chat_template_kwargs`; the server
  otherwise starts every reply with a thinking block. Checked on a 0.8B model.
- **MNLI model.** `microsoft/deberta-large-mnli` is downloaded on first use; it is not in the local cache.

## Licence

Not chosen yet. Add a LICENSE file before publishing.
