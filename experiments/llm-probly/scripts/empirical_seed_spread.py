"""How much the AUROC of empirical p(True) depends on the sampling seed.

Empirical p(True) draws 10 judgments per question, so its score moves with the seed. This
script scores every question of one cache with several seed bases (question i gets base + i,
as in the plugin) and reports the AUROC of each run, their mean and spread. The result goes to
``results/<model>/<dataset>_<n>/analysis/p_true_empirical_seeds.json``.

Example:
    uv run python -m scripts.empirical_seed_spread --model qwen0.5b
"""

from __future__ import annotations

import argparse
import json
import statistics
from typing import Any

from common.data import cache_path, load_jsonl
from common.io import RESULTS_ROOT
from methods import p_true_empirical
from sklearn.metrics import roc_auc_score

SEED_BASES = (42, 1042, 2042, 3042, 4042)


def seed_summary(aurocs: list[float]) -> dict[str, float]:
    """Mean, sample standard deviation, minimum and maximum of the AUROCs of the seed runs."""
    return {
        "mean": statistics.fmean(aurocs),
        "sd": statistics.stdev(aurocs) if len(aurocs) > 1 else 0.0,
        "min": min(aurocs),
        "max": max(aurocs),
    }


def main() -> None:
    """Score the cache once per seed base and save the AUROCs."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="short name from configs/registry/models.yaml")
    parser.add_argument("--dataset", default="triviaqa")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--seeds", default=",".join(map(str, SEED_BASES)), help="comma-separated seed bases")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="float32")
    args = parser.parse_args()

    from scripts.run_benchmark import load_llm  # noqa: PLC0415 - loads torch

    rows = load_jsonl(cache_path(args.model, args.n, args.dataset))
    wrong = [0 if row["correct"] else 1 for row in rows]  # uncertainty should be high on wrong answers
    model, tok = load_llm({"model": args.model, "device": args.device, "precision": args.precision})

    runs: list[dict[str, Any]] = []
    for base in (int(s) for s in args.seeds.split(",")):
        p_true_empirical.SEED = base
        record = p_true_empirical.score(rows, model, tok)
        auroc = float(roc_auc_score(wrong, record["uncertainty"]))
        parsed = statistics.fmean(record["parsed_fraction"])
        runs.append({"seed_base": base, "auroc": auroc, "failed": int(sum(record["failed"])), "parse_rate": parsed})
        print(f"seed base {base:5d}: AUROC {auroc:.3f}, parse rate {parsed:.3f}, failed {runs[-1]['failed']}")

    summary = seed_summary([run["auroc"] for run in runs])
    print(f"AUROC mean {summary['mean']:.3f}, sd {summary['sd']:.3f}, range {summary['min']:.3f}-{summary['max']:.3f}")
    folder = RESULTS_ROOT / args.model / f"{args.dataset}_{args.n}" / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "p_true_empirical_seeds.json"
    payload = {"model": rows[0]["model"], "n": len(rows), "runs": runs, "auroc": summary}
    out.write_text(json.dumps(payload, indent=2) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
