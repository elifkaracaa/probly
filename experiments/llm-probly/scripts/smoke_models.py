"""Smoke test of the generation backend on new model families: does every model give usable answers?

For each model (default: every ``candidate`` with backend ``hf`` in ``configs/registry/models.yaml``)
the script loads it, answers a few TriviaQA questions greedily and with a few samples, and checks
what the caches need: a non-empty greedy answer to every question and finite raw and processed
log-probs (the pass criterion). Answers that hit ``max_new_tokens``, empty samples and teacher
forcing that disagrees with generation are reported as quirks. It also records what
differs between families (the "quirks"): chat template, BOS handling, system role, pad token,
the sampling settings in the model's own ``generation_config``, think blocks.

Run from ``experiments/llm-probly``. Without ``--models`` every candidate is loaded in turn,
Phi-4-mini included (about 15 GB in float32): on a machine with 16 GB or less, pass ``--models``
and leave it out, since the system stops a process that runs out of memory before Python can
record the error. On a CPU without bf16 support, run Gemma in float32 (its models.yaml default)
rather than bfloat16, which is very slow there. ::

    uv run python -m scripts.smoke_models                      # every candidate
    uv run python -m scripts.smoke_models --models qwen3-1.7b olmo2-1b
    uv run python -m scripts.smoke_models --models phi4-mini --precision bfloat16

Writes ``results/smoke/<model>.json`` (every answer and check) and rebuilds
``results/smoke/summary.md`` from all JSON files there, so runs on different machines add up.
A model that cannot be loaded (gated repository without access, too little memory) is recorded
with its error and the script goes on with the next one.
"""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
import gc
import json
import math
import platform
import time
from typing import TYPE_CHECKING, Any

from common import io
from common.backends import generation_params, load_backend
from common.backends.hf import HFBackend, encode, render_prompt
from common.correctness import is_correct
from common.data import DEFAULT_SEED, load_questions
from common.models import load_models
from scripts.generate import build_prompt
import torch
import transformers

if TYPE_CHECKING:
    from pathlib import Path

    from common.backends.base import Generation, GenerationParams

TOLERANCE = 1e-4
"""Largest raw log-prob difference between generation and teacher forcing that counts as agreement."""
DATES = (datetime.now(UTC), datetime.now(UTC) - timedelta(days=1))
"""Today and yesterday (UTC): a template that writes the local date into the prompt matches one of them."""
NATIVE_KEYS = ("do_sample", "temperature", "top_p", "top_k", "repetition_penalty")
"""Sampling settings of a model's own generation_config (what cache v2 used without G2)."""


def smoke_dir() -> Path:
    """Folder of the smoke results (``results/smoke``)."""
    return io.RESULTS_ROOT / "smoke"


def candidates() -> list[str]:
    """Models the smoke test runs by default: every hf candidate of models.yaml."""
    return [name for name, spec in load_models().items() if spec.status == "candidate" and spec.backend == "hf"]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Read the command line options."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=None, help="default: every hf candidate in models.yaml")
    parser.add_argument("--questions", type=int, default=5)
    parser.add_argument("--samples", type=int, default=3, help="sampled answers per question")
    parser.add_argument("--device", default="cpu", help="cpu or mps (Apple GPU)")
    parser.add_argument("--precision", default=None, help="default: the model's precision in models.yaml")
    return parser.parse_args(argv)


def template_quirks(backend: HFBackend) -> dict[str, Any]:
    """How the model's tokenizer and template behave, independent of any answer."""
    tok, spec = backend.tok, backend.spec
    user = [{"role": "user", "content": "Question: What is the capital of France?"}]
    text, templated = render_prompt(tok, user, spec.chat_template_kwargs)
    bos = tok.bos_token_id
    ids = encode(tok, text, templated=templated, device="cpu")["input_ids"][0].tolist()
    v2_ids = tok([text], add_special_tokens=True)["input_ids"][0]
    try:
        render_prompt(tok, [{"role": "system", "content": "Answer briefly."}, *user], spec.chat_template_kwargs)
        system_role = True
    except Exception:  # noqa: BLE001  # templates raise their own error types (jinja TemplateError)
        system_role = False
    native = backend.model.generation_config
    return {
        "chat_template": templated,
        "prompt_tail": text[-80:],
        "bos_token": tok.bos_token,
        "bos_count": ids.count(bos) if bos is not None else 0,
        "bos_count_with_special_tokens": v2_ids.count(bos) if bos is not None else 0,
        "system_role": system_role,
        "think_in_prompt": "<think>" in text,
        "date_in_prompt": any(d.strftime(f) in text for d in DATES for f in ("%d %b %Y", "%Y-%m-%d")),
        "pad_token": tok.pad_token,
        "pad_is_eos": tok.pad_token_id is not None and tok.pad_token_id == tok.eos_token_id,
        "eos_ids": native.eos_token_id,
        "stop_token_count": len(backend._stop_config.eos_token_id),  # noqa: SLF001
        "native_generation": {k: getattr(native, k, None) for k in NATIVE_KEYS},
    }


def finite(values: list[float]) -> bool:
    """True if every value is a finite number."""
    return all(math.isfinite(v) for v in values)


def answer_record(g: Generation, params: GenerationParams) -> dict[str, Any]:
    """One answer with the values the checks look at."""
    return {
        "text": g.text,
        "tokens": len(g.token_logprobs),
        "hit_limit": len(g.token_logprobs) >= params.max_new_tokens,
        "finite": finite(g.token_logprobs + g.token_logprobs_raw + g.token_entropies + g.token_entropies_raw),
        "think": "<think" in g.text or "</think>" in g.text,
        "ll_mean": g.ll_mean,
        "ll_mean_raw": g.ll_mean_raw,
    }


def smoke_question(backend: HFBackend, question: dict, params: GenerationParams, samples: int) -> dict[str, Any]:
    """Greedy answer, samples and the teacher-forcing check for one question."""
    prompt = build_prompt(question)
    transformers.set_seed(DEFAULT_SEED + question["id"])  # as generate.py: reruns give the same samples
    start = time.perf_counter()
    greedy = backend.generate(prompt, params, n=1, do_sample=False)[0]
    sampled = backend.generate(prompt, params, n=samples, do_sample=True) if samples else []
    seconds = time.perf_counter() - start
    forced, _ = backend.teacher_force(prompt, [greedy.text], [len(greedy.token_logprobs_raw)])[0]
    same_count = len(forced) == len(greedy.token_logprobs_raw)
    diff = max((abs(a - b) for a, b in zip(forced, greedy.token_logprobs_raw, strict=False)), default=0.0)
    return {
        "id": question["id"],
        "question": question["question"],
        "correct": is_correct(greedy.text, question["aliases"]),
        "greedy": answer_record(greedy, params),
        "samples": [answer_record(g, params) for g in sampled],
        "teacher_forcing": {"same_token_count": same_count, "max_abs_diff": diff if same_count else None},
        "seconds": round(seconds, 2),
    }


def summarize(questions: list[dict[str, Any]], template: dict[str, Any]) -> dict[str, Any]:
    """Counts over all answers, the pass verdict and the quirks found."""
    answers = [a for q in questions for a in [q["greedy"], *q["samples"]]]
    empty = sum(not a["text"] for a in answers)
    nonfinite = sum(not a["finite"] for a in answers)
    limit = sum(a["hit_limit"] for a in answers)
    think = sum(a["think"] for a in answers)
    greedy_empty = sum(not q["greedy"]["text"] for q in questions)
    agree = [q["teacher_forcing"] for q in questions]
    max_diff = max((t["max_abs_diff"] for t in agree if t["max_abs_diff"] is not None), default=None)
    retokenized = sum(
        not t["same_token_count"] or (t["max_abs_diff"] is not None and t["max_abs_diff"] > TOLERANCE) for t in agree
    )
    quirks = []
    if not template["chat_template"]:
        quirks.append("no chat template: plain message sent")
    if template["bos_count_with_special_tokens"] > 1:
        quirks.append("template has BOS: without G3 the prompt gets a second one")
    if template["bos_count"] > 1:
        quirks.append(f"prompt still has {template['bos_count']} BOS tokens")
    if not template["system_role"]:
        quirks.append("no system role in the template")
    if template["think_in_prompt"]:
        quirks.append("think block in the prompt")
    if template.get("date_in_prompt"):
        quirks.append("today's date in the prompt: caches depend on the day (fix date_string in models.yaml)")
    if template["pad_is_eos"]:
        quirks.append("no pad token: EOS used as pad")
    native = {k: v for k, v in template["native_generation"].items() if v is not None and k != "do_sample"}
    if native:
        quirks.append(
            "own sampling settings (ignored by the backend): " + ", ".join(f"{k}={v}" for k, v in native.items())
        )
    if think:
        quirks.append(f"think blocks in {think}/{len(answers)} answers")
    if limit:
        quirks.append(f"{limit}/{len(answers)} answers hit max_new_tokens")
    if empty:
        quirks.append(f"{empty}/{len(answers)} empty answers")
    if retokenized:
        quirks.append(
            f"teacher forcing disagrees on {retokenized}/{len(agree)} greedy answers: the text re-tokenizes "
            "into other tokens than were generated (rescoring by text is not exact for this tokenizer)"
        )
    return {
        "answers": len(answers),
        "empty": empty,
        "nonfinite": nonfinite,
        "hit_limit": limit,
        "think": think,
        "greedy_correct": sum(q["correct"] for q in questions),
        "questions": len(questions),
        "mean_greedy_tokens": round(sum(q["greedy"]["tokens"] for q in questions) / max(len(questions), 1), 1),
        "teacher_forcing_max_abs_diff": max_diff,
        "seconds_per_question": round(sum(q["seconds"] for q in questions) / max(len(questions), 1), 2),
        "teacher_forcing_disagreements": retokenized,
        # usable for caches: every greedy answer has text and every value is finite; the rest are quirks
        "passed": bool(answers) and greedy_empty == 0 and nonfinite == 0,
        "quirks": quirks,
    }


def smoke_model(name: str, args: argparse.Namespace, questions: list[dict]) -> dict[str, Any]:
    """Load one model and run the smoke test; a load error is recorded instead of raised."""
    record: dict[str, Any] = {
        "model": name,
        "date": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": args.device,
        "machine": platform.platform(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
    }
    start = time.perf_counter()
    try:
        backend = load_backend(name, device=args.device, precision=args.precision)
    except Exception as exc:  # noqa: BLE001  # gated repos, missing memory, unknown architectures: all recorded
        return record | {"loaded": False, "error": f"{type(exc).__name__}: {exc}"[:500], "passed": False}
    if not isinstance(backend, HFBackend):
        return record | {"loaded": False, "error": "not an hf backend", "passed": False}
    params = generation_params(backend.spec)
    record |= {
        "loaded": True,
        "hf_id": backend.spec.hf_id,
        "precision": args.precision or backend.spec.precision,
        "load_seconds": round(time.perf_counter() - start, 1),
        "generation_params": params.as_dict(),
        "template": template_quirks(backend),
    }
    results = []
    for q in questions:
        results.append(smoke_question(backend, q, params, args.samples))
        print(f"  {name} [{len(results)}/{len(questions)}] {results[-1]['greedy']['text'][:60]!r}", flush=True)
    del backend
    gc.collect()
    record["questions"] = results
    record["summary"] = summarize(results, record["template"])
    record["passed"] = record["summary"]["passed"]
    return record


def summary_table(records: list[dict[str, Any]]) -> str:
    """Markdown table of every smoke record: one row per model, quirks in the last column."""
    lines = [
        "| model | passed | correct (greedy) | mean tokens | hit limit | TF max diff | s/question | quirks |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in sorted(records, key=lambda r: r["model"]):
        if not r.get("loaded"):
            lines.append(f"| {r['model']} | not loaded | | | | | | {r.get('error', '')[:120]} |")
            continue
        s = r["summary"]
        diff = s["teacher_forcing_max_abs_diff"]
        lines.append(
            f"| {r['model']} | {'yes' if s['passed'] else 'no'} | {s['greedy_correct']}/{s['questions']} "
            f"| {s['mean_greedy_tokens']} | {s['hit_limit']}/{s['answers']} "
            f"| {'' if diff is None else f'{diff:.1e}'} | {s['seconds_per_question']} | {'; '.join(s['quirks'])} |"
        )
    return "\n".join(lines) + "\n"


def write_summary() -> Path:
    """Rebuild ``results/smoke/summary.md`` from every smoke JSON file.

    The quirks are derived again from the stored answers and template facts, so the table follows
    the current wording of ``summarize`` for records written by an older version.
    """
    records = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(smoke_dir().glob("*.json"))]
    for r in records:
        if r.get("loaded"):
            r["summary"] = summarize(r["questions"], r["template"])
    path = smoke_dir() / "summary.md"
    path.write_text("# Smoke test of the generation backend\n\n" + summary_table(records), encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> None:
    """Smoke-test the models and write one JSON per model plus the summary table."""
    args = parse_args(argv)
    names = args.models or candidates()
    questions = load_questions("triviaqa", args.questions)
    smoke_dir().mkdir(parents=True, exist_ok=True)
    for name in names:
        print(f"{name}: loading", flush=True)
        record = smoke_model(name, args, questions)
        (smoke_dir() / f"{name}.json").write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")
        verdict = (
            "passed" if record["passed"] else ("not loaded: " + record["error"] if not record["loaded"] else "FAILED")
        )
        print(f"{name}: {verdict}", flush=True)
    path = write_summary()
    print(path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
