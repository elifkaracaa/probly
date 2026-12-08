"""Reply parsing and scoring rules of the self-evaluation methods, without torch.

One copy of the rules for every path that runs verbalized confidence or empirical p(True): the
Hugging Face plugins (``methods/verbalized_2s.py``, ``methods/p_true_empirical.py``) and text-only
paths such as a model behind an API. A fix here changes all of them at once (the week-1 copies had
to be fixed one by one in #147).

:func:`verbalized_confidence` and :func:`sampled_judgments` run the two methods through any
``ModelBackend`` (``common/backends``), using only ``chat`` and ``generate``, so they also work for a
backend that returns text and nothing else. Their generation settings are the model's
``models.yaml`` settings with the method's own values on top (:func:`verbalized_params`,
:func:`judgment_params`); :func:`call_settings` gives what a call used, for the score record.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING, Any

from common.backends.base import generation_params
from probly.representer.self_evaluation.text import build_self_evaluation_text, parse_judgment

if TYPE_CHECKING:
    from collections.abc import Sequence

    from common.backends.base import GenerationParams, ModelBackend
    from common.models import ModelSpec

ASK = {
    100: "How confident are you that your answer is correct? Reply with only a number between 0 and 100.",
    10: "How confident are you that your answer is correct? Reply with only a number between 0 and 10.",
}

PERCENT_SCALE = 100
"""The 0-100 scale, where a reply like "0.99" is read as a fraction."""

# Prompt experiment: the plain prompts above make the small models answer almost always "95" or "100". This variant
# tells the model what the ends of the scale mean, so that low numbers become a possible answer.
ASK_ANCHORED = (
    "How confident are you that your answer is correct? Reply with only a number from 0 to 10, "
    "where 0 means your answer is certainly wrong and 10 means it is certainly correct."
)


FRACTION = re.compile(r"(\d+(?:\.\d+)?)\s*(?:/|out of)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
"""A stated fraction such as "8 out of 10" or "8/10"."""

PERCENT = re.compile(r"(\d+(?:\.\d+)?)\s*(?:%|percent\b)", re.IGNORECASE)
"""A stated percentage such as "85%" or "90 percent"."""


def parse_confidence(reply: str, scale: int) -> float | None:
    """Turn the number in the reply into a confidence in 0..1, or None if there is no number.

    A stated fraction ("8 out of 10", "8/10") or percentage ("85%", "90 percent") is read as it is
    written, whatever ``scale`` was asked. Otherwise the first number is read on ``scale``: on the
    0-100 scale, decimals that are at most 1 (like "0.99") are already a fraction and are taken as
    they are. On the 0-10 scale they are not: "1.0" there means 1 out of 10.
    """
    fraction = FRACTION.search(reply)
    if fraction is not None and float(fraction.group(2)) > 0:
        return min(max(float(fraction.group(1)) / float(fraction.group(2)), 0.0), 1.0)
    percent = PERCENT.search(reply)
    if percent is not None:
        return min(max(float(percent.group(1)) / 100, 0.0), 1.0)
    match = re.search(r"(\d+(?:\.\d+)?)", reply)
    if match is None:
        return None
    value = float(match.group(1))
    if scale == PERCENT_SCALE and "." in match.group(1) and value <= 1.0:
        return value
    return min(max(value, 0.0), scale) / scale


@dataclass(frozen=True)
class EmpiricalJudgment:
    """Empirical p(True) of one question, read from its sampled replies.

    Attributes:
        p_true: Share of True among the readable replies; None if no reply could be read.
        parsed_fraction: Share of replies that could be read as True or False.
    """

    p_true: float | None
    parsed_fraction: float

    @property
    def failed(self) -> bool:
        """No reply could be read, so the question has no score."""
        return self.p_true is None

    @property
    def uncertainty(self) -> float:
        """``1 - p_true``, or 1.0 for a failed question (CONTRACT.md rule 3)."""
        return 1.0 if self.p_true is None else 1.0 - self.p_true


def empirical_p_true(replies: Sequence[str]) -> EmpiricalJudgment:
    """Read the sampled judgments of one question (``parse_judgment``) as empirical p(True).

    p(True) = True replies / readable replies. A reply that is neither True nor False is not counted:
    counting it as False would make an unreadable reply look like a "no".
    """
    judgments = [parse_judgment(text) for text in replies]
    parsed = [judgment for judgment in judgments if judgment is not None]
    fraction = len(parsed) / len(judgments) if judgments else 0.0
    return EmpiricalJudgment(sum(parsed) / len(parsed) if parsed else None, fraction)


VERBALIZED_MAX_NEW_TOKENS = 8
"""Length of the verbalized reply (a number; longer replies are cut)."""

JUDGMENT_TEMPERATURE = 1.0
JUDGMENT_MAX_NEW_TOKENS = 3
N_JUDGMENTS = 10
"""Empirical p(True): 10 replies at temperature 1, 3 tokens each (Kadavath et al.)."""


def verbalized_params(spec: ModelSpec) -> GenerationParams:
    """Settings of a verbalized-confidence call: the model's ``models.yaml`` settings, 8 tokens, greedy.

    A run config's generation overrides are not applied: they are about sampling the answers, while
    this call asks about an answer that already exists (docs/decisions.md, "Self-evaluation code").
    Taking the registry settings keeps the backend path equal to the HF plugin, whose sampler reads
    the same values from the model (20/20 identical replies on qwen0.5b; with a fixed
    ``repetition_penalty=1.0`` only 2/20).
    """
    return generation_params(spec).with_overrides(max_new_tokens=VERBALIZED_MAX_NEW_TOKENS, num_samples=1)


def judgment_params(spec: ModelSpec) -> GenerationParams:
    """Settings of the sampled judgments: the model's ``models.yaml`` settings at temperature 1, 3 tokens."""
    return generation_params(spec).with_overrides(
        temperature=JUDGMENT_TEMPERATURE, max_new_tokens=JUDGMENT_MAX_NEW_TOKENS, num_samples=N_JUDGMENTS
    )


def call_settings(backend: ModelBackend, params: GenerationParams) -> dict[str, Any]:
    """What a self-evaluation call used, for the score record.

    Stores the parameters and the ones the backend could not apply (an API without ``top_k``, say),
    so a result can be reproduced without reading the code.
    """
    return {"generation_params": params.as_dict(), "ignored_params": sorted(backend.ignored_params)}


def verbalized_confidence(
    backend: ModelBackend,
    question: str,
    answer: str,
    scale: int = PERCENT_SCALE,
    ask: str | None = None,
) -> tuple[float, bool, str]:
    """Verbalized confidence (2S) of the model in its own answer, through any backend.

    The conversation is the question, the model's answer and the confidence question (``ask``, or
    ``ASK[scale]``); the greedy reply (:func:`verbalized_params`) is read with :func:`parse_confidence`.

    Returns:
        ``(confidence in 0..1, failed, raw reply)``; an unreadable reply gives ``(0.0, True, reply)``.
    """
    messages = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": ask or ASK[scale]},
    ]
    reply = backend.chat(messages, verbalized_params(backend.spec))
    confidence = parse_confidence(reply, scale)
    return (0.0, True, reply) if confidence is None else (confidence, False, reply)


def sampled_judgments(
    backend: ModelBackend,
    question: str,
    answer: str,
    n: int = N_JUDGMENTS,
) -> tuple[EmpiricalJudgment, list[str]]:
    """Empirical p(True) of the model in its own answer, through any backend.

    Samples ``n`` replies to the True/False prompt (``build_self_evaluation_text``) with
    :func:`judgment_params` and reads them with :func:`empirical_p_true`.

    Returns:
        The judgment and the raw replies (stored by the callers, so a parser change needs no rerun).
    """
    prompt = build_self_evaluation_text(question, answer)
    params = judgment_params(backend.spec).with_overrides(num_samples=n)  # the record shows the real n
    replies = [generation.text for generation in backend.generate(prompt, params, n=n, do_sample=True)]
    return empirical_p_true(replies), replies


def backend_for(model: Any, tok: Any, model_id: str) -> ModelBackend:  # noqa: ANN401  (an LLM or a backend)
    """The backend a self-evaluation plugin runs through.

    The runner passes a backend itself when there is no local model object (a text-only API model);
    a local Hugging Face model and tokenizer are wrapped in ``HFBackend`` with the ``models.yaml`` entry
    whose ``hf_id`` is ``model_id``, so chat-template options, one BOS and the registry's generation
    settings apply (G2-G4), the same for every family.

    Raises:
        ValueError: If a local model has no ``models.yaml`` entry with that ``hf_id``.
    """
    if hasattr(model, "chat"):  # already a ModelBackend
        return model
    from common.backends.hf import HFBackend  # noqa: PLC0415  (loads torch; this module stays torch-free)
    from common.models import load_models  # noqa: PLC0415

    specs = [spec for spec in load_models().values() if spec.backend == "hf" and spec.hf_id == model_id]
    if not specs:
        msg = f"no models.yaml entry with hf_id {model_id!r}; the backend needs its settings"
        raise ValueError(msg)
    return HFBackend(specs[0], model, tok)
