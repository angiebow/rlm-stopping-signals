# Status against the paper draft

Superseded: the earlier version of this file listed missing components. The repository now
contains code for all of them. What remains open is data and runs, below.

## Implemented (unit-tested unless noted)

| Paper component | Module | Tested by |
|---|---|---|
| Base RLM, rlms 0.1.3, caps 20 turns and 30 min, depth 1 | `rlm_driver.py` (live) | smoke run only |
| Reasoning off, decoding T=0.7 / top-p 0.8 / top-k 20 / rep 1.1 | `experiments/run_plain.py`, `mlx_client.py` | request body checked against server |
| Draft probe (greedy, <=48 tokens, UNKNOWN) | `probes.py`, `rlm_driver.py` | live smoke run |
| P(True): Yes/No, top-5, normalised, fallback | `signals.ptrue_score` | `test_signals.py` |
| FLARE: min token probability of draft | `signals.flare_min_prob` | `test_signals.py`, `test_replay.py` |
| Semantic Entropy: 10 samples T=1.0, T=0.1 draft, MNLI clustering, SE_disc and SE_w | `signals.semantic_entropy`, `mnli.py`, `rlm_driver.py` | `test_signals.py`, `test_probes_and_clients.py` (clustering with a stub entailment; the DeBERTa model is not run) |
| Knee on distinct documents, min 3 docs, slope ratio | `signals.distinct_docs_seen`, `knee.py`, `replay.py` | `test_knee.py`, `test_replay.py` |
| Gate 2 rule: T >= 3, non-UNKNOWN draft, signal passes theta | `replay.py` | `test_replay.py` |
| Replay of one plain run for every threshold | `replay.py`, `sweep.py` | `test_replay.py` |
| theta* (max net accuracy), fixed/broke, savings | `replay.summarise`, `sweep.py` | `test_replay.py` |
| Exact McNemar | `analysis/stats.py` | `test_mcnemar.py` |
| HotpotQA Distractor, 7,405 validation questions | `data.hotpotqa_queries` | loads (7,405 rows) |
| BrowseComp-Plus, 150-query subset, de-obfuscation | `data.browsecomp_queries` | decrypts; 150 queries built; `test_data.py` |

## Open (needs runs or data that this machine does not have)

1. **Paper-scale runs.** Qwen3.5-35B-A3B (4-bit) is not cached. The paper used an M3 Ultra; this
   machine has 24 GB of RAM.
2. **HotpotQA at 7,405 questions and BrowseComp-Plus at 150 questions**, live, then `sweep.py`.
3. **DeBERTa-large MNLI** is downloaded on first use. Not yet run.
4. **Assumptions to confirm** (listed in `configs/experiment.json` and the README): the scorer,
   the BrowseComp-Plus subset draw, the theta step sizes, the document-matching rule for Knee,
   and the tie-breaking in theta*.

## Results

None. `results/` is empty by design: nothing here should be read as the paper's numbers.
