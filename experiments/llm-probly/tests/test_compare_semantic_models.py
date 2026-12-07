"""Tests for ``scripts/compare_semantic_models.py`` (cache checks, metrics, table)."""

from __future__ import annotations

import math

from common.nli_matrix import NLI_MODELS, NliSettings, matrix_fingerprint, save_nli_cache
import numpy as np
import pytest
import torch

from scripts import compare_semantic_models as compare

ROWS = [
    {"id": 0, "model": "fake", "question": "q0", "greedy_answer": "Paris", "samples": ["Paris", "Lyon"]},
    {"id": 1, "model": "fake", "question": "q1", "greedy_answer": "1969", "samples": ["1969", "1969"]},
]


def test_the_third_nli_model_has_a_short_name():
    assert NliSettings(model="roberta-large").hf_name == NLI_MODELS["roberta-large"] == "FacebookAI/roberta-large-mnli"
    assert compare.SETUPS["roberta-large"].tag == "roberta-large"


def save(path, rows, settings, fingerprints):
    matrices = [torch.zeros(len(r["samples"]) + 1, len(r["samples"]) + 1, 3) for r in rows]
    save_nli_cache(
        path,
        matrices,
        [r["id"] for r in rows],
        nli_model=settings.hf_name,
        use_question=settings.use_question,
        seconds_per_question=0.1,
        fingerprints=fingerprints,
    )


def test_a_cache_is_used_only_when_every_fingerprint_matches(tmp_path):
    settings = NliSettings()
    good = [matrix_fingerprint(r, settings) for r in ROWS]
    save(tmp_path / "good.npz", ROWS, settings, good)
    assert compare.checked_cache(tmp_path / "good.npz", ROWS, settings) is not None
    save(tmp_path / "stale.npz", ROWS, settings, [good[0], "another answer set"])
    assert compare.checked_cache(tmp_path / "stale.npz", ROWS, settings) is None  # samples changed since
    assert compare.checked_cache(tmp_path / "missing.npz", ROWS, settings) is None


@pytest.mark.parametrize(
    ("low", "high", "word"), [(0.01, 0.05, "better"), (-0.05, -0.01, "worse"), (-0.02, 0.03, "tie")]
)
def test_verdict(low, high, word):
    assert compare.verdict(low, high) == word


def test_the_table_has_one_row_per_setup_and_marks_the_reference():
    setup = {
        "tag": "t",
        "source": "benchmark cache",
        "seconds_per_question": 0.5,
        "auroc": dict.fromkeys(compare.SCORES, 0.7),
        "se_auroc_ci": [0.6, 0.8],
        "se_vs_reference": {"diff": 0.0, "ci_low": -0.01, "ci_high": 0.02},
        "spearman_se": 1.0,
        "spearman_eigval": 1.0,
        "mean_ari": 1.0,
        "same_clusters": 1.0,
        "mean_clusters": 2.0,
    }
    results = {"qwen0.5b": {"n": 2, "accuracy": 0.5, "setups": {compare.REFERENCE: setup, "other": setup}}}
    text = compare.write_markdown(results, "TriviaQA", 2)
    assert "## qwen0.5b (2 questions, accuracy 0.50)" in text
    assert f"| {compare.REFERENCE} | 0.700 [0.60-0.80] |" in text
    assert "| reference |" in text
    assert "| other |" in text
    assert "+0.000 [-0.010, +0.020] tie" in text


def test_score_setup_reads_the_raw_likelihoods_like_the_plugin():
    matrix = torch.zeros(3, 3, 3)
    matrix[..., 0] = 1.0  # contradiction everywhere: every sample is its own cluster
    for i in range(3):
        matrix[i, i] = torch.tensor([0.0, 0.0, 1.0])
    row = {**ROWS[1], "samples_ll_mean": [-0.1, -0.1], "samples_ll_mean_raw": [-0.1, -3.0]}
    raw = compare.score_setup([row], [matrix], NliSettings())[0]["semantic_entropy"][0]
    processed = compare.score_setup([{**row, "samples_ll_mean_raw": None}], [matrix], NliSettings())[0]
    assert processed["semantic_entropy"][0] == pytest.approx(math.log(2))  # equal weights
    assert raw < processed["semantic_entropy"][0]  # the raw weights favour one cluster


def test_score_setup_gives_every_score_and_the_clusters():
    matrix = torch.zeros(3, 3, 3)
    matrix[..., 2] = 1.0  # every answer entails every other one: one cluster
    rows = [{**ROWS[1], "samples_ll_mean": [-0.1, -0.2]}]
    scores, clusters = compare.score_setup(rows, [matrix], NliSettings())
    assert set(scores) == set(compare.SCORES)
    assert clusters == [[0, 0]]
    assert scores["semantic_entropy"][0] == pytest.approx(0.0)
    assert np.isfinite(scores["eig_val_laplacian"][0])
