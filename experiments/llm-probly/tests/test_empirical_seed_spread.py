"""Tests of scripts/empirical_seed_spread.py: the summary of the seed runs."""

from __future__ import annotations

import pytest

from scripts import empirical_seed_spread


def test_the_summary_gives_mean_sample_sd_and_range():
    summary = empirical_seed_spread.seed_summary([0.6, 0.7, 0.8])
    assert summary == pytest.approx({"mean": 0.7, "sd": 0.1, "min": 0.6, "max": 0.8})


def test_one_run_has_no_spread():
    assert empirical_seed_spread.seed_summary([0.64])["sd"] == 0.0
