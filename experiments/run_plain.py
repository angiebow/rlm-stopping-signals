"""Run the base RLM with per-turn probes logged (no stopping), one line per question.

Resumable: questions already in the output file are skipped.

Example (paper settings; needs two mlx_lm.server instances, see README):
  python experiments/run_plain.py --dataset hotpotqa --root-url http://localhost:8080/v1 \
      --root-model mlx-community/Qwen3.5-35B-A3B-4bit \
      --worker-url http://localhost:8081/v1 --worker-model mlx-community/Qwen3.5-2B-4bit \
      --out results/raw/hotpotqa_plain.jsonl --limit 10
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))

from stopping_signals.data import browsecomp_queries, hotpotqa_queries  # noqa: E402
from stopping_signals.mnli import make_deberta_entails  # noqa: E402
from stopping_signals.mlx_client import PAPER_EXTRA_BODY  # noqa: E402
from stopping_signals.rlm_driver import build_rlm  # noqa: E402

# Paper decoding (Section III-B): T=0.7, top-p 0.8, top-k 20, repetition penalty 1.1,
# reasoning off. top_k, repetition_penalty and chat_template_kwargs go through extra_body.
PAPER_SAMPLING = {
    "temperature": 0.7,
    "top_p": 0.8,
    "extra_body": {**PAPER_EXTRA_BODY, "top_k": 20, "repetition_penalty": 1.1},
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=["hotpotqa", "browsecomp"], required=True)
    ap.add_argument("--root-url", required=True)
    ap.add_argument("--root-model", required=True)
    ap.add_argument("--worker-url", required=True)
    ap.add_argument("--worker-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--no-mnli", action="store_true",
                    help="skip Semantic Entropy clustering (SE rules then never fire)")
    args = ap.parse_args()

    queries = (hotpotqa_queries(limit=args.limit) if args.dataset == "hotpotqa"
               else browsecomp_queries(n=args.limit or 150))
    done = set()
    if os.path.exists(args.out):
        with open(args.out) as f:
            done = {json.loads(line)["qid"] for line in f if line.strip()}

    entails = None if args.no_mnli else make_deberta_entails()
    rlm = build_rlm(root_url=args.root_url, root_model=args.root_model,
                    worker_url=args.worker_url, worker_model=args.worker_model,
                    entails=entails,
                    sampling={"root": PAPER_SAMPLING, "worker": PAPER_SAMPLING})
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "a") as f:
        for q in queries:
            if q.qid in done:
                continue
            run = rlm.run_query(q)
            f.write(json.dumps(dataclasses.asdict(run)) + "\n")
            f.flush()
            print(f"{q.qid}\tcorrect={run.correct}\tturns={run.total_turns}\t"
                  f"time={run.total_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
