"""Tests for common/self_eval.py: the shared, torch-free rules of the self-evaluation methods."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys

from common import self_eval, verbalized
from common.self_eval import empirical_p_true
import pytest

from probly.representer.self_evaluation import huggingface, text

ROOT = Path(__file__).resolve().parents[1]


def test_the_rules_load_without_torch():
    code = "import sys, common.self_eval; sys.exit('torch' in sys.modules)"
    result = subprocess.run([sys.executable, "-c", code], cwd=ROOT, check=False)  # noqa: S603 - fixed code, this interpreter
    assert result.returncode == 0


def test_moved_names_are_the_same_objects_at_their_old_place():
    assert verbalized.parse_confidence is self_eval.parse_confidence
    assert verbalized.ASK is self_eval.ASK
    assert verbalized.ASK_ANCHORED is self_eval.ASK_ANCHORED
    assert huggingface.parse_judgment is text.parse_judgment
    assert huggingface.build_self_evaluation_text is text.build_self_evaluation_text


@pytest.mark.parametrize(
    ("replies", "p_true", "parsed_fraction"),
    [
        (["A"] * 4 + ["B"] + ["..."] * 5, 0.8, 0.5),  # unreadable replies are not counted as False
        (["True", "(B)", "False", "b"], 0.25, 1.0),
        (["False"] * 3, 0.0, 1.0),  # a clear "no" is a valid answer, not a failure
    ],
)
def test_empirical_p_true(replies, p_true, parsed_fraction):
    judgment = empirical_p_true(replies)
    assert judgment.p_true == pytest.approx(p_true)
    assert judgment.parsed_fraction == pytest.approx(parsed_fraction)
    assert not judgment.failed
    assert judgment.uncertainty == pytest.approx(1 - p_true)


@pytest.mark.parametrize("replies", [["maybe", "", "I think so"], []])
def test_no_readable_reply_is_failed_with_uncertainty_one(replies):
    judgment = empirical_p_true(replies)
    assert judgment.failed
    assert judgment.p_true is None
    assert judgment.uncertainty == 1.0
