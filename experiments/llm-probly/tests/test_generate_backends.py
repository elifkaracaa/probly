"""generate.py writes a cache through any backend: a text-only backend gives a valid v3 cache with null log-probs.

The text-only model is ``ollama-qwen0.5b`` (backend ``openai_compat``) answered by the fake
``/v1/chat/completions`` server of ``tests/test_openai_compat_backend.py``: no network, no model.
"""

from __future__ import annotations

import json
import sys
from typing import TYPE_CHECKING

from common import data
from common.models import get_model
import pytest
from tests.test_openai_compat_backend import FakeServer, backend_for

from scripts import generate

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

QUESTIONS = [{"id": i, "question": f"question {i}", "aliases": ["Paris"]} for i in range(3)]


@pytest.fixture
def server() -> Iterator[FakeServer]:
    s = FakeServer()
    yield s
    s.close()


def run_generate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, server: FakeServer, model: str) -> list[dict]:
    monkeypatch.setattr(data, "DATA_DIR", tmp_path)
    monkeypatch.setattr(generate, "load_questions", lambda *_a, **_k: QUESTIONS)
    monkeypatch.setattr(generate, "load_backend", lambda *_a, **_k: backend_for(server))
    monkeypatch.setattr(sys, "argv", ["generate", "--model", model, "--n", str(len(QUESTIONS))])
    generate.main()
    return data.load_jsonl(data.cache_path(model, len(QUESTIONS)))


def test_every_registry_model_can_be_generated():
    assert generate.MODELS["qwen0.5b"] == "Qwen/Qwen2.5-0.5B-Instruct"
    assert generate.MODELS["ollama-qwen0.5b"] == get_model("ollama-qwen0.5b").model_id


def test_a_text_only_backend_writes_a_v3_cache_with_null_logprobs(monkeypatch, tmp_path, server):
    rows = run_generate(monkeypatch, tmp_path, server, "ollama-qwen0.5b")

    assert [r["id"] for r in rows] == [0, 1, 2]
    for row in rows:
        assert row["greedy_answer"] == "Paris 0"
        assert row["samples"] == [f"Paris {i}" for i in range(10)]
        # every log-prob field is there and null: 0.0 would read as a certain answer
        assert {k: row[k] for k in generate.LOGPROB_FIELDS} == dict.fromkeys(generate.LOGPROB_FIELDS)
        assert row["model"] == get_model("ollama-qwen0.5b").model_id

    meta = json.loads(data.cache_path("ollama-qwen0.5b", 3, suffix=".meta.json").read_text())
    run = meta["settings"]
    assert run["cache_version"] == generate.CACHE_VERSION
    assert run["backend"] == "openai_compat"
    assert run["logprob_source"] == "none"
    assert run["precision"] is None  # a server model has no local dtype
    assert run["ignored_generation_params"] == ["repetition_penalty", "top_k"]
    assert meta["finished"] is not None


def test_a_text_only_cache_has_the_fields_of_an_hf_cache():
    """Same keys as a row of the hf backend, so readers can test for null instead of a missing key."""
    from common.backends.openai_compat import text_only_generation  # noqa: PLC0415

    g = text_only_generation("Paris")
    with_logprobs = generate.cache_fields(g, [g])
    without = generate.cache_fields(g, [g], logprobs=False)
    assert set(with_logprobs) == set(without)
    assert without["greedy_ll_mean"] is None
    assert with_logprobs["greedy_ll_mean"] == 0.0  # what the cache held before: looks like certainty


def test_hf_models_keep_their_logprob_source():
    assert generate.has_logprobs("qwen0.5b")
    assert not generate.has_logprobs("ollama-qwen0.5b")
