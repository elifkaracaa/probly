"""Level-2 check of the two sampled self-eval methods on the first questions of a cache (default 20).

Runs ``verbalized_2s`` and ``p_true_empirical`` through their plugins on the first ``--questions``
rows of ``data/<model>/<dataset>_<n>.jsonl`` and saves, per method, the parse rate (the level-2
check of ``common/support.py``, needs >= 0.95), the failed rows and every reply, so a failure can be
traced to its cause. The result goes to ``results/<model>/<dataset>_<n>/analysis/self_eval_check.json``.

Example:
    uv run python -m scripts.self_eval_check --model gemma3-1b
"""

from __future__ import annotations

import argparse
import json
import statistics
from typing import Any

from common.data import cache_path, load_jsonl
from common.io import RESULTS_ROOT
from common.support import MIN_PARSE_RATE

METHODS = ("verbalized_2s", "p_true_empirical")


def check(record: dict[str, Any]) -> dict[str, Any]:
    """Parse rate, failed rows and replies of one plugin record."""
    if "parsed_fraction" in record:
        rate = statistics.fmean(record["parsed_fraction"])
    else:
        rate = 1.0 - statistics.fmean(record["failed"])
    return {
        "parse_rate": rate,
        "passed": rate >= MIN_PARSE_RATE,
        "failed_ids": [i for i, failed in zip(record["ids"], record["failed"], strict=True) if failed],
        "replies": record.get("replies", []),
        "call_settings": record.get("call_settings"),
    }


def main() -> None:
    """Run the two methods on the first questions and save the check."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="short name from configs/registry/models.yaml")
    parser.add_argument("--dataset", default="triviaqa")
    parser.add_argument("--n", type=int, default=200, help="cache size to read")
    parser.add_argument("--questions", type=int, default=20, help="how many questions to score")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="float32")
    args = parser.parse_args()

    import importlib  # noqa: PLC0415

    from scripts.run_benchmark import load_llm  # noqa: PLC0415 - loads torch

    rows = load_jsonl(cache_path(args.model, args.n, args.dataset))[: args.questions]
    model, tok = load_llm({"model": args.model, "device": args.device, "precision": args.precision})
    report: dict[str, Any] = {"model": rows[0]["model"], "questions": len(rows), "methods": {}}
    for method in METHODS:
        record = importlib.import_module(f"methods.{method}").score(rows, model, tok)
        result = check(record)
        report["methods"][method] = result
        verdict = "pass" if result["passed"] else "fail"
        print(f"{method:18s} parse rate {result['parse_rate']:.3f} failed {len(result['failed_ids'])} {verdict}")
    folder = RESULTS_ROOT / args.model / f"{args.dataset}_{args.n}" / "analysis"
    folder.mkdir(parents=True, exist_ok=True)
    out = folder / "self_eval_check.json"
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
