# Benchmarking Runtime Stopping Signals for On-Device Recursive Language Models

Code, configs, and per-question results for the paper *Benchmarking Runtime Stopping
Signals for On-Device Recursive Language Models*.

This repository reproduces every number and figure in the paper. It contains only the code
path the paper uses: the Base RLM, the four stopping signals (P(True), FLARE, Semantic
Entropy, Knee), the Gate 2 stopping rule, and the statistics scripts. Other experimental
conditions from the wider project (P(IK) router, relevance gate, DRAGIN) are out of scope.

## Layout (planned)

```
configs/        one YAML per configuration (Base RLM, each signal, theta sweep points)
src/            Base RLM wrapper, signal implementations, Gate 2 stopping rule
scripts/        dataset preparation, run drivers, sweep runner
results/
  raw/          per-question JSONL from every run (answers, turns, tokens, time, signal values)
  tables/       CSVs behind Tables I-IV of the paper
  figures/      Pareto figure (Fig. 2) and architecture source
analysis/       aggregation, exact McNemar test, Pareto plots
paper/          LaTeX source (IEEE / AAIML version)
tests/          unit tests for signal math and the stopping rule
```

## Reproducing the paper

1. Hardware: Apple Silicon (the paper used an M3 Ultra Mac Studio). MLX is required.
2. Pinned versions: `rlms==0.1.3`, Qwen3.5-35B-A3B (4-bit) as root, Qwen3.5-2B as sub-worker,
   served via MLX.
3. Decoding: reasoning off, temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.1.
   Caps: 20 root turns, 30-minute timeout per query.
4. Datasets: HotpotQA Distractor (all 7,405 questions); BrowseComp-Plus (150-query subset).
5. Run the Base RLM, then each signal at its tabled threshold, then `analysis/` to regenerate
   the tables and the McNemar p-values.

Exact commands are added in `scripts/README.md` once the pipeline is verified end to end.

## Status

Partial. Two pieces are extracted and tested: the Knee slope-ratio function and the exact
McNemar test (`pytest` passes, 5 tests). The four stopping signals, the Gate 2 loop, the
Base RLM setup, and the raw per-question results are not in any local repository. See
`MISSING.md` for the table of what is missing and where it differs.

## Notes before publishing

- Anonymous review: if the venue is double-blind, do not publish this repository under a
  personal name or account until review ends. Remove author names from the README and
  commit metadata.
- Add a LICENSE before making the repository public. The license choice is the authors' to make.
