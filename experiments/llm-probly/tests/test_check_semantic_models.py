"""Tests for ``scripts/check_semantic_models.py`` (cli check-semantic): checks and their records."""

from __future__ import annotations

import cli
from common import io
from common.nli_matrix import nli_settings
from common.semantic_checks import SemanticModelError
from common.support import SEMANTIC_MODELS, load_records
from methods import _se_common
import pytest
from scripts.compare_semantic_models import SETUPS
from tests.test_semantic_checks import FakeNliClusterer

from scripts import check_semantic_models as check


@pytest.fixture
def results(monkeypatch, tmp_path):
    """Records go to a temporary results folder; the loader returns the clusterer set by the test."""
    monkeypatch.setattr(io, "RESULTS_ROOT", tmp_path)
    loaded = {"clusterer": FakeNliClusterer()}
    monkeypatch.setattr(_se_common, "get_clusterer", lambda: loaded["clusterer"])
    return loaded


@pytest.mark.usefixtures("results")
def test_a_passing_model_is_recorded_as_passed():
    check.main(["--setups", "deberta-large"])
    record = load_records(SEMANTIC_MODELS)["semantic_probe:deberta-large"]
    assert record["passed"] is True
    assert "check_semantic_models" in record["source"]


def test_a_failing_model_is_recorded_as_failed_and_the_exit_status_is_1(results, capsys):
    results["clusterer"] = FakeNliClusterer(permute=True)
    with pytest.raises(SystemExit) as stop:
        check.main(["--setups", "deberta-base", "roberta-large"])
    assert stop.value.code == 1
    records = load_records(SEMANTIC_MODELS)
    assert records["semantic_probe:deberta-base"]["passed"] is False
    assert records["semantic_probe:roberta-large"]["passed"] is False  # every setup is checked and recorded
    assert "FAILED" in capsys.readouterr().out


@pytest.mark.usefixtures("results")
def test_a_model_rejected_while_loading_is_recorded_as_failed(monkeypatch):
    def reject() -> None:
        msg = "label mapping: broken"
        raise SemanticModelError(msg)

    monkeypatch.setattr(_se_common, "get_clusterer", reject)
    with pytest.raises(SystemExit):
        check.main(["--setups", "deberta-large"])
    assert load_records(SEMANTIC_MODELS)["semantic_probe:deberta-large"]["passed"] is False


@pytest.mark.usefixtures("results")
def test_every_setup_records_its_own_tag():
    check.main([])
    assert set(load_records(SEMANTIC_MODELS)) == {f"semantic_probe:{s.tag}" for s in SETUPS.values()}


@pytest.mark.usefixtures("results")
def test_the_global_settings_are_restored():
    before = nli_settings()
    check.main(["--setups", "mpnet @ 0.8"])
    assert nli_settings() == before


@pytest.mark.usefixtures("results")
def test_cli_check_semantic_runs_the_script():
    cli.main(["check-semantic", "--setups", "deberta-large"])
    assert load_records(SEMANTIC_MODELS)["semantic_probe:deberta-large"]["passed"] is True
