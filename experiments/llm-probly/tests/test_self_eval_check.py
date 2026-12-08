"""Tests of scripts/self_eval_check.py: the parse-rate check of a plugin record."""

from __future__ import annotations

import pytest

from scripts import self_eval_check


def test_parse_rate_of_empirical_is_the_mean_parsed_fraction():
    record = {"ids": [0, 1], "failed": [False, False], "parsed_fraction": [1.0, 0.9], "replies": [["A"], ["B"]]}
    result = self_eval_check.check(record)
    assert result["parse_rate"] == pytest.approx(0.95)
    assert result["passed"] is True
    assert result["failed_ids"] == []
    assert result["replies"] == [["A"], ["B"]]


def test_parse_rate_of_verbalized_is_one_minus_the_failed_share():
    record = {"ids": [3, 4, 5, 6], "failed": [False, True, False, False]}
    result = self_eval_check.check(record)
    assert result["parse_rate"] == pytest.approx(0.75)
    assert result["passed"] is False
    assert result["failed_ids"] == [4]
