"""Tests for scripts/smoke_models.py with the tiny offline model (no download)."""

from __future__ import annotations

import dataclasses
import json

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
pytest.importorskip("tokenizers")

from common import io
from common.backends.hf import HFBackend
from common.models import get_model
from tests.test_generation import tiny_model

from scripts import smoke_models

QUESTIONS = [{"id": i, "question": "the Paris", "aliases": ["Paris"]} for i in range(2)]


def tiny_backend(*_args: object, **_kwargs: object) -> HFBackend:
    model, tok = tiny_model(0)
    spec = dataclasses.replace(get_model("qwen3-1.7b"), generation={"max_new_tokens": 4})
    return HFBackend(spec, model, tok)


@pytest.fixture
def redirected(tmp_path, monkeypatch):
    monkeypatch.setattr(io, "RESULTS_ROOT", tmp_path)
    monkeypatch.setattr(smoke_models, "load_questions", lambda *_a, **_k: QUESTIONS)
    monkeypatch.setattr(smoke_models, "build_prompt", lambda q: f"Question: {q['question']}")
    return tmp_path


def test_candidates_are_the_hf_models_not_yet_benchmarked():
    names = smoke_models.candidates()
    assert "qwen3-1.7b" in names
    assert "olmo2-1b" in names
    assert "qwen0.5b" not in names  # benchmarked
    assert "ollama-qwen0.5b" not in names  # not hf


def test_smoke_run_writes_a_record_and_the_summary(redirected, monkeypatch):
    monkeypatch.setattr(smoke_models, "load_backend", tiny_backend)
    smoke_models.main(["--models", "qwen3-1.7b", "--samples", "2"])

    record = json.loads((redirected / "smoke" / "qwen3-1.7b.json").read_text())
    assert record["loaded"] is True
    assert len(record["questions"]) == 2
    summary = record["summary"]
    assert summary["answers"] == 6  # (1 greedy + 2 samples) x 2 questions
    assert summary["nonfinite"] == 0
    assert record["passed"] == summary["passed"]
    assert record["template"]["chat_template"] is True
    assert "| qwen3-1.7b |" in (redirected / "smoke" / "summary.md").read_text()


def test_a_model_that_does_not_load_is_recorded_and_skipped(redirected, monkeypatch):
    def gated(name, **_kwargs):
        if name == "llama3.2-1b":
            msg = "You are trying to access a gated repo."
            raise OSError(msg)
        return tiny_backend()

    monkeypatch.setattr(smoke_models, "load_backend", gated)
    smoke_models.main(["--models", "llama3.2-1b", "olmo2-1b", "--samples", "0"])

    llama = json.loads((redirected / "smoke" / "llama3.2-1b.json").read_text())
    assert llama["loaded"] is False
    assert "gated repo" in llama["error"]
    assert json.loads((redirected / "smoke" / "olmo2-1b.json").read_text())["loaded"] is True
    table = (redirected / "smoke" / "summary.md").read_text()
    assert "| llama3.2-1b | not loaded |" in table


def test_quirks_name_what_the_answers_and_template_show():
    template = {
        "chat_template": True,
        "bos_count": 1,
        "bos_count_with_special_tokens": 2,
        "system_role": False,
        "think_in_prompt": False,
        "pad_is_eos": True,
        "native_generation": {"do_sample": True, "temperature": 0.6, "top_p": None, "top_k": None},
    }
    answer = {"text": "<think>", "tokens": 32, "hit_limit": True, "finite": True, "think": True}
    question = {"greedy": answer, "samples": [], "correct": False, "seconds": 1.0}
    question["teacher_forcing"] = {"same_token_count": True, "max_abs_diff": 1e-6}
    summary = smoke_models.summarize([question], template)
    quirks = " | ".join(summary["quirks"])
    for expected in (
        "second one",
        "no system role",
        "EOS used as pad",
        "temperature=0.6",
        "think blocks",
        "max_new_tokens",
    ):
        assert expected in quirks
    assert summary["passed"] is True  # quirks are reported, they do not fail the smoke test


def test_an_empty_greedy_answer_fails_the_smoke_test():
    template = {
        "chat_template": True,
        "bos_count": 0,
        "bos_count_with_special_tokens": 0,
        "system_role": True,
        "think_in_prompt": False,
        "pad_is_eos": False,
        "native_generation": {},
    }
    answer = {"text": "", "tokens": 0, "hit_limit": False, "finite": True, "think": False}
    question = {"greedy": answer, "samples": [], "correct": False, "seconds": 1.0}
    question["teacher_forcing"] = {"same_token_count": True, "max_abs_diff": 0.0}
    summary = smoke_models.summarize([question], template)
    assert summary["passed"] is False
    assert "1/1 empty answers" in summary["quirks"]


def test_an_empty_sample_and_a_retokenized_answer_are_quirks_not_failures():
    template = {
        "chat_template": True,
        "bos_count": 1,
        "bos_count_with_special_tokens": 1,
        "system_role": True,
        "think_in_prompt": False,
        "pad_is_eos": False,
        "native_generation": {},
    }
    greedy = {"text": "1830", "tokens": 2, "hit_limit": False, "finite": True, "think": False}
    empty = {"text": "", "tokens": 0, "hit_limit": False, "finite": True, "think": False}
    question = {"greedy": greedy, "samples": [empty], "correct": True, "seconds": 1.0}
    # generated "183" + "0", the text re-tokenizes as "18" + "30": same count, other values
    question["teacher_forcing"] = {"same_token_count": True, "max_abs_diff": 15.1}
    summary = smoke_models.summarize([question], template)
    assert summary["passed"] is True
    assert summary["teacher_forcing_disagreements"] == 1
    quirks = " | ".join(summary["quirks"])
    assert "1/2 empty answers" in quirks
    assert "re-tokenizes" in quirks
