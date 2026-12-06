"""Verbalized confidence, two-stage (2S): ask the model how confident it is in its own answer.

Moved from scripts/r3_methods.py (week 1) so that the plugin in methods/ does not import from scripts/.
The prompts and the reply parser live in ``common/self_eval.py`` (no torch), shared with text-only
paths; they are re-exported here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from common.self_eval import (  # noqa: F401  (ASK_ANCHORED, PERCENT_SCALE: re-exported for older imports)
    ASK,
    ASK_ANCHORED,
    PERCENT_SCALE,
    parse_confidence,
)
from probly.representer.sampler.huggingface import HFTextGenerationSampler

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase


def verbalized_2s(
    model: PreTrainedModel,
    tok: PreTrainedTokenizerBase,
    question: str,
    answer: str,
    scale: int = 100,
    ask: str | None = None,
) -> tuple[float, bool, str]:
    """Return (confidence 0..1, failed, raw reply). Unreadable replies give confidence 0 (uncertainty 1.0).

    ``ask`` replaces the default question for ``scale`` (used by the anchored-prompt experiment).
    """
    chat = [
        {"role": "user", "content": question},
        {"role": "assistant", "content": answer},
        {"role": "user", "content": ask or ASK[scale]},
    ]
    sampler = HFTextGenerationSampler(
        model, tok, num_samples=1, do_sample=False, max_new_tokens=8, with_log_likelihood=False
    )
    reply = str(sampler([chat]).tensor.text[0, 0])
    confidence = parse_confidence(reply, scale)
    return (0.0, True, reply) if confidence is None else (confidence, False, reply)
