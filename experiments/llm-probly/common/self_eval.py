"""Reply parsing and scoring rules of the self-evaluation methods, without torch.

One copy of the rules for every path that runs verbalized confidence or empirical p(True): the
Hugging Face plugins (``methods/verbalized_2s.py``, ``methods/p_true_empirical.py``) and text-only
paths such as a model behind an API. A fix here changes all of them at once (the week-1 copies had
to be fixed one by one in #147).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import TYPE_CHECKING

from probly.representer.self_evaluation.text import parse_judgment

if TYPE_CHECKING:
    from collections.abc import Sequence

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
