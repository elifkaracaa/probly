"""Empirical p(True): share of 10 sampled "(A) True / (B) False" judgments that say True.

The model judges its own answer 10 times at temperature 1.0 (with the registry's top-k / top-p).

Runs through the model's backend (``common.self_eval.sampled_judgments``): a local model is wrapped in
``HFBackend``, a text-only API model is called through its own backend, so every family gets the same
implementation with the settings of models.yaml (docs/decisions.md). Each question is sampled with its
own seed (``SEED + position``), so a score does not depend on the questions before it.
No logits needed, but 10 sampled replies per question (the most expensive method).
p_true = True replies / readable replies; a reply that is neither True nor False is not counted
(counting it as False would make an unreadable reply look like a "no").
Uncertainty = 1 - p_true (score contract rule 1). If no reply is readable, the row is failed.
Also stores parsed_fraction per question: how many of the 10 replies could be
read as True or False (the empirical version of coverage), the raw replies, so that a change of
the parser needs no rerun, and the generation settings the calls used.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

from common.self_eval import N_JUDGMENTS, backend_for, call_settings, judgment_params, sampled_judgments
import torch

if TYPE_CHECKING:
    from common.backends.base import ModelBackend
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

NAME = "p_true_empirical"
IMPLEMENTATION = "common.self_eval.sampled_judgments (backend)"
"""Where the judgments come from, stored in every record."""
N_SAMPLES = N_JUDGMENTS
SEED: int = 42  # question i is sampled with seed SEED + i


def score(
    rows: list[dict[str, Any]],
    model: PreTrainedModel | ModelBackend | None = None,
    tok: PreTrainedTokenizerBase | None = None,
) -> dict[str, Any]:
    """Score the greedy answer of every row with empirical p(True)."""
    if model is None:
        msg = f"{NAME} needs the model (needs_model=True in common/registry.py)"
        raise ValueError(msg)

    backend = backend_for(model, tok, rows[0]["model"])
    uncertainty, failed, parsed_fraction, replies = [], [], [], []
    start = time.perf_counter()
    for position, row in enumerate(rows):
        torch.manual_seed(SEED + position)  # own seed per question (a text-only backend ignores it)
        judgment, texts = sampled_judgments(backend, row["question"], row["greedy_answer"], n=N_SAMPLES)
        uncertainty.append(judgment.uncertainty)
        failed.append(judgment.failed)
        parsed_fraction.append(judgment.parsed_fraction)
        replies.append(texts)
    seconds = (time.perf_counter() - start) / len(rows)

    record = {
        "method": NAME,
        "model": rows[0]["model"],
        "answer": "greedy",
        "probability": True,  # uncertainty = 1 - probability, so summary.py computes ECE
        "parsed_fraction": parsed_fraction,
        "replies": replies,
        "ids": [row["id"] for row in rows],
        "uncertainty": uncertainty,
        "failed": failed,
        "seconds_per_question": seconds,
        "model_calls_per_question": N_SAMPLES,
        # Provenance: scores of earlier implementations are not reproducible with this one.
        "implementation": IMPLEMENTATION,
        "call_settings": call_settings(backend, judgment_params(backend.spec).with_overrides(num_samples=N_SAMPLES)),
    }
    local = getattr(backend, "model", None)  # a local model: where it ran (provenance)
    if local is not None:
        record["seed"] = SEED  # torch's seed reaches only a local model; a text-only backend ignores it
        record["device"] = str(local.device)
        record["dtype"] = str(local.dtype).removeprefix("torch.")
    return record
