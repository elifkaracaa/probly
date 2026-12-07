"""Prompt text and reply parsing of self-evaluation (p(True)), without torch.

The Hugging Face evaluator (``huggingface.py``) and text-only paths (a model behind an API, which
only returns text) share these two functions, so every path asks the same question and reads the
replies the same way.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


def build_self_evaluation_text(question: str, answer: str, brainstorm: Sequence[str] | None = None) -> str:
    """Build the multiple-choice prompt text that asks whether an answer is true.

    Args:
        question: The question.
        answer: The possible answer that is evaluated.
        brainstorm: Optional other answers of the model, shown as brainstormed ideas.

    Returns:
        The prompt text, ending with ``The possible answer is:``.
    """
    ideas = f"Here are some ideas that were brainstormed: {', '.join(brainstorm)}\n" if brainstorm else ""
    return (
        f"Question: {question}\n"
        f"{ideas}"
        f"Possible answer: {answer}\n"
        "Is the possible answer:\n"
        " (A) True\n"
        " (B) False\n"
        "The possible answer is:"
    )


def parse_judgment(text: str) -> bool | None:
    """Read a sampled reply to the multiple-choice prompt as a judgment.

    Leading markdown, quotes and brackets are ignored. A reply counts as ``True`` if it starts with
    ``true`` or with the option ``A`` and as ``False`` if it starts with ``false`` or the option ``B``.

    Args:
        text: The decoded reply of the model.

    Returns:
        ``True``, ``False``, or ``None`` if the reply can be read as neither.
    """
    cleaned = re.sub(r"^[^0-9a-z]+", "", text.strip().lower())
    if cleaned.startswith("true"):
        return True
    if cleaned.startswith("false"):
        return False
    option = re.match(r"^([ab])(?![0-9a-z_])", cleaned)
    if option is None:
        return None
    return option.group(1) == "a"
