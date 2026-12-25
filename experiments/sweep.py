"""Replay every (signal, theta) on the plain runs; pick theta* and test it against Base RLM.

theta* is the value that maximises net accuracy against the Base RLM (paper, Section
III-D). It is chosen on the same questions it is reported on, so results are optimistic.

Example:
  python experiments/sweep.py --dataset hotpotqa --runs results/raw/hotpotqa_plain.jsonl
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, ROOT)

from analysis.stats import mcnemar_exact  # noqa: E402
from stopping_signals.replay import PlainRun, TurnRecord, replay, summarise, sweep  # noqa: E402


def load_runs(path: str) -> list[PlainRun]:
    runs = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            d["turns"] = [TurnRecord(**t) for t in d["turns"]]
            runs.append(PlainRun(**d))
    return runs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--runs", required=True)
    ap.add_argument("--config", default=os.path.join(ROOT, "configs", "experiment.json"))
    ap.add_argument("--outdir", default=os.path.join(ROOT, "results", "tables"))
    args = ap.parse_args()

    with open(args.config) as f:
        cfg = json.load(f)
    runs = load_runs(args.runs)
    base_correct = [r.correct for r in runs]
    os.makedirs(args.outdir, exist_ok=True)

    sweep_rows, star_rows = [], []
    for signal, spec in cfg["theta_grids"].items():
        best = None
        for theta in spec["values"]:
            outs = sweep(runs, signal, theta)
            s = summarise(runs, outs)
            row = {"dataset": args.dataset, "signal": signal, "rule": spec["rule"],
                   "theta": theta, **s}
            sweep_rows.append(row)
            if best is None or s["delta_correct"] > best["delta_correct"]:
                best = dict(row, outs=outs)
        mc = mcnemar_exact([o.correct for o in best["outs"]], base_correct)
        star_rows.append({"dataset": args.dataset, "signal": signal,
                          "theta_star": best["theta"], "delta_pp": round(best["delta_pp"], 2),
                          "fixed": best["fixed"], "broke": best["broke"],
                          "p_value": mc["p_value"], "turns_saved": round(best["turns_saved"], 4),
                          "tokens_saved": round(best["tokens_saved"], 4),
                          "time_saved": round(best["time_saved"], 4),
                          "fired": best["fired"], "n": best["n"]})

    def write(name, rows):
        if not rows:
            return
        path = os.path.join(args.outdir, name)
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print("wrote", path)

    n = len(runs)
    base_row = {
        "dataset": args.dataset, "N": n,
        "acc": round(sum(base_correct) / n, 4) if n else 0.0,
        "mean_turns": round(sum(r.total_turns for r in runs) / n, 2) if n else 0.0,
        "mean_time_min": round(sum(r.total_elapsed for r in runs) / n / 60, 2) if n else 0.0,
        "timeouts": sum(1 for r in runs if r.total_elapsed >= cfg["caps"]["max_timeout_s"]),
    }
    write(f"{args.dataset}_baseline.csv", [base_row])
    write(f"{args.dataset}_sweep.csv", sweep_rows)
    write(f"{args.dataset}_theta_star.csv", star_rows)


if __name__ == "__main__":
    main()
