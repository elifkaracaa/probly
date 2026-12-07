"""Tests of scripts/sanity_self_eval.py: the sanity rows and the result built from a plugin record."""

from __future__ import annotations

from common.sanity import SANITY
import pytest

from scripts import sanity_self_eval


def test_every_sanity_question_gets_a_right_and_a_wrong_row_with_its_samples():
    samples = {SANITY[0][0]: ["Paris", "Lyon"]}
    rows = sanity_self_eval.sanity_rows("org/model", samples)
    assert len(rows) == 2 * len(SANITY)
    assert [row["id"] for row in rows] == list(range(len(rows)))
    assert (rows[0]["greedy_answer"], rows[1]["greedy_answer"]) == (SANITY[0][1], SANITY[0][2])
    assert rows[0]["samples"] == rows[1]["samples"] == ["Paris", "Lyon"]
    assert rows[2]["samples"] == []  # no samples for that question
    assert {row["model"] for row in rows} == {"org/model"}


def test_the_result_turns_uncertainty_into_confidence_and_counts_failures():
    rows = sanity_self_eval.sanity_rows("org/model", {})
    right_sure = [0.1 if i % 2 == 0 else 0.9 for i in range(len(rows))]  # low uncertainty on right answers
    record = {"uncertainty": right_sure, "failed": [False] * len(rows), "parsed_fraction": [1.0] * len(rows)}
    result = sanity_self_eval.sanity_from_record(record, rows)
    assert result["auroc"] == pytest.approx(1.0)
    assert result["gap"] == pytest.approx(0.8)
    assert (result["failed"], result["mean_parsed_fraction"]) == (0, 1.0)
    assert "mean_coverage" not in result


def test_failed_rows_count_as_zero_confidence():
    rows = sanity_self_eval.sanity_rows("org/model", {})
    record = {"uncertainty": [1.0] * len(rows), "failed": [True] * len(rows), "coverage": [0.2] * len(rows)}
    result = sanity_self_eval.sanity_from_record(record, rows)
    assert result["auroc"] == pytest.approx(0.5)  # all ties: no signal
    assert (result["failed"], result["mean_coverage"]) == (len(rows), pytest.approx(0.2))
