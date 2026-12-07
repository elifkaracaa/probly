"""Sanity test of the self-evaluation methods on one model (level 2 of ``common/support.py``).

Each of the 10 questions in ``common.sanity.SANITY`` is scored twice by the method's own plugin:
once with the right answer and once with a wrong one. The AUROC of the confidences (right =
positive) is saved as ``results/sanity/<method>_<model>.json``, the file ``common.support`` reads.

Brainstorm p(True) needs samples of the model for each question. They are generated once
through the backend (the benchmark prompt, the model's models.yaml settings, seed 42) and kept in
``data/<model>/sanity_samples.json``.

``cocoa_p_true`` multiplies (1 - p(True)) of ``p_true_zeroshot`` with the inconsistency of the
samples, so its p(True) call is the zero-shot one. Its sanity check is recorded from the
zero-shot result (``sanity_auroc:cocoa_p_true`` in ``results/validation/<model>.json``).

``--mode chat_groups`` runs the two log-prob p(True) methods with the prompt inside the model's chat
template instead of the plain text (``plain_ab``, the plugins' mode), and saves them as
``p_true_chat_groups_<zeroshot|brainstorm>_<model>.json``, to choose the p(True) mode of a family by
coverage and sanity. Note: ``HFSelfEvaluator`` applies the chat template without the model's
``chat_template_kwargs`` (Qwen3 then gets its thinking template).

Example:
    uv run python -m scripts.sanity_self_eval --model gemma3-1b
    uv run python -m scripts.sanity_self_eval --model gemma3-1b --mode chat_groups
"""

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING, Any

from common.data import DATA_DIR
from common.io import RESULTS_ROOT
from common.models import get_model
from common.sanity import SANITY, run_sanity, save_sanity
from common.support import MIN_SANITY_AUROC, record_check

if TYPE_CHECKING:
    from common.backends import ModelBackend

METHODS = ("p_true_zeroshot", "p_true_brainstorm", "p_true_empirical", "verbalized_2s")
LOGPROB_P_TRUE = ("p_true_zeroshot", "p_true_brainstorm")
MODES = ("plain_ab", "chat_groups")
N_SAMPLES = 10
SEED = 42


def sanity_rows(model_id: str, samples: dict[str, list[str]]) -> list[dict[str, Any]]:
    """Two rows per sanity question, the right answer first, in the shape the plugins read."""
    rows = []
    for question, right, wrong in SANITY:
        for answer in (right, wrong):
            rows.append(
                {
                    "id": len(rows),
                    "model": model_id,
                    "question": question,
                    "greedy_answer": answer,
                    "samples": samples.get(question, []),
                }
            )
    return rows


def sanity_from_record(record: dict[str, Any], rows: list[dict[str, Any]]) -> dict[str, Any]:
    """The sanity result of a plugin record: confidence = 1 - uncertainty (a failed row counts as 0)."""
    confidence = {
        (row["question"], row["greedy_answer"]): 1.0 - u for row, u in zip(rows, record["uncertainty"], strict=True)
    }
    result = run_sanity(lambda question, answer, _samples: confidence[(question, answer)])
    result["failed"] = int(sum(record["failed"]))
    for key in ("coverage", "parsed_fraction"):
        if key in record:
            result[f"mean_{key}"] = float(sum(record[key]) / len(record[key]))
    return result


def sanity_samples(backend: ModelBackend, name: str) -> dict[str, list[str]]:
    """Samples of the model for every sanity question: read from the data folder, or generated once."""
    path = DATA_DIR / name / "sanity_samples.json"
    if path.exists():
        return json.loads(path.read_text())
    from common.backends import generation_params  # noqa: PLC0415
    from scripts.generate import build_prompt  # noqa: PLC0415
    import torch  # noqa: PLC0415

    params = generation_params(backend.spec).with_overrides(num_samples=N_SAMPLES)
    samples = {}
    for position, (question, _right, _wrong) in enumerate(SANITY):
        torch.manual_seed(SEED + position)
        generations = backend.generate(build_prompt({"question": question}), params, n=N_SAMPLES, do_sample=True)
        samples[question] = [g.text.strip().split("\n")[0] for g in generations]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(samples, indent=2) + "\n")
    return samples


def main() -> None:
    """Run the sanity test of the chosen methods on one model and save the results."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="short name from configs/registry/models.yaml")
    parser.add_argument("--methods", default=",".join(METHODS), help="comma-separated, default: all four")
    parser.add_argument("--mode", choices=MODES, default="plain_ab", help="prompt mode of the log-prob p(True)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--precision", default="float32")
    args = parser.parse_args()

    import importlib  # noqa: PLC0415

    from common.backends import load_backend  # noqa: PLC0415

    spec = get_model(args.model)
    backend = load_backend(args.model, device=args.device, precision=args.precision)
    local = getattr(backend, "model", None)
    model, tok = (local, backend.tok) if local is not None else (backend, None)  # ty: ignore[missing-attribute]
    model_id = spec.hf_id or args.model
    samples = sanity_samples(backend, args.model)
    rows = sanity_rows(model_id, samples)

    methods = args.methods.split(",")
    if args.mode != "plain_ab":  # only the log-prob p(True) methods have a prompt mode
        methods = [m for m in methods if m in LOGPROB_P_TRUE]
    for method in methods:
        module = importlib.import_module(f"methods.{method}")
        if method in LOGPROB_P_TRUE:
            module.MODE = args.mode  # ty: ignore[missing-attribute]
        record = module.score(rows, model, tok)
        result = sanity_from_record(record, rows)
        name = method if args.mode == "plain_ab" else f"p_true_{args.mode}_{method.removeprefix('p_true_')}"
        path = save_sanity(result, name, model_id, RESULTS_ROOT / "sanity")
        verdict = "pass" if result["auroc"] > MIN_SANITY_AUROC else "fail"
        coverage = f" coverage {result['mean_coverage']:.3f}" if "mean_coverage" in result else ""
        scores = f"AUROC {result['auroc']:.3f} gap {result['gap']:+.3f}{coverage}"
        print(f"{name:28s} {scores} failed {result['failed']} {verdict}")
        print(f"   -> {path}")
        if method == "p_true_zeroshot" and args.mode == "plain_ab":
            record_check(
                args.model,
                "sanity_auroc:cocoa_p_true",
                passed=result["auroc"] > MIN_SANITY_AUROC,
                value=result["auroc"],
                source=f"results/sanity/{path.name} (cocoa_p_true's p(True) is the zero-shot call)",
            )


if __name__ == "__main__":
    main()
