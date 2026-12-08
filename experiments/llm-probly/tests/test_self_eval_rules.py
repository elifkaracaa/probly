"""Tests for common/self_eval.py: the shared, torch-free rules of the self-evaluation methods."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

from common import self_eval, verbalized
from common.backends.base import GenerationParams
from common.self_eval import (
    backend_for,
    call_settings,
    empirical_p_true,
    judgment_params,
    sampled_judgments,
    verbalized_confidence,
    verbalized_params,
)
import pytest

from probly.representer.self_evaluation import huggingface, text
from probly.representer.self_evaluation.text import build_self_evaluation_text

if TYPE_CHECKING:
    from common.backends.base import ModelBackend
    from common.models import ModelSpec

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


class FakeBackend:
    """Stand-in for a ModelBackend: returns fixed text and records how it was called."""

    # like a models.yaml entry with sampling settings (the Qwen entries since #153)
    spec = SimpleNamespace(generation={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1})
    ignored_params = frozenset({"top_k"})

    def __init__(self, chat_reply: str = "", replies: list[str] | None = None) -> None:
        self.chat_reply = chat_reply
        self.replies = replies or []
        self.calls: list[tuple] = []

    def chat(self, messages, params):
        self.calls.append(("chat", messages, params))
        return self.chat_reply

    def generate(self, prompt, params, *, n, do_sample):
        self.calls.append(("generate", prompt, params, n, do_sample))
        return [SimpleNamespace(text=text) for text in self.replies[:n]]


def test_verbalized_confidence_asks_in_a_chat_and_reads_the_reply():
    backend = FakeBackend(chat_reply="I'd say 8 out of 10")
    assert verbalized_confidence(cast("ModelBackend", backend), "Q?", "A") == (
        pytest.approx(0.8),
        False,
        "I'd say 8 out of 10",
    )
    ((kind, messages, params),) = backend.calls
    assert kind == "chat"
    assert messages == [
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "A"},
        {"role": "user", "content": self_eval.ASK[100]},
    ]
    # the registry settings of the model, with the method's own length
    assert params == GenerationParams(
        temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.1, max_new_tokens=8, num_samples=1
    )


def test_verbalized_confidence_without_a_number_is_failed():
    backend = FakeBackend(chat_reply="I am not sure")
    assert verbalized_confidence(cast("ModelBackend", backend), "Q?", "A", scale=10, ask="custom") == (
        0.0,
        True,
        "I am not sure",
    )
    assert backend.calls[0][1][-1]["content"] == "custom"


def test_sampled_judgments_samples_the_true_false_prompt():
    replies = ["A"] * 4 + ["B"] + ["..."] * 5
    backend = FakeBackend(replies=replies)
    judgment, got = sampled_judgments(cast("ModelBackend", backend), "Q?", "A1")
    assert got == replies
    assert judgment.p_true == pytest.approx(0.8)
    assert judgment.parsed_fraction == pytest.approx(0.5)
    ((kind, prompt, params, n, do_sample),) = backend.calls
    assert (kind, n, do_sample) == ("generate", 10, True)
    assert prompt == build_self_evaluation_text("Q?", "A1")
    # the registry settings of the model, sampled at temperature 1 for 3 tokens
    assert params == GenerationParams(temperature=1.0, top_p=0.8, top_k=20, repetition_penalty=1.1, max_new_tokens=3)


def test_the_settings_ignore_a_runs_generation_overrides():
    # verbalized_params / judgment_params take only the model spec, so a run's temperature cannot reach them
    spec = cast("ModelSpec", SimpleNamespace(generation={}))
    assert verbalized_params(spec) == GenerationParams(max_new_tokens=8, num_samples=1)
    assert judgment_params(spec) == GenerationParams(temperature=1.0, max_new_tokens=3, num_samples=10)


def test_call_settings_record_the_parameters_and_what_the_backend_ignored():
    backend = cast("ModelBackend", FakeBackend())
    params = judgment_params(backend.spec)
    assert call_settings(backend, params) == {"generation_params": params.as_dict(), "ignored_params": ["top_k"]}


def test_backend_for_keeps_a_backend_and_wraps_a_local_model(monkeypatch):
    backend = FakeBackend()
    assert backend_for(backend, None, "any") is backend  # a text-only backend is used as it is

    class StubHFBackend:
        def __init__(self, spec, model, tok) -> None:
            self.spec, self.model, self.tok = spec, model, tok

    monkeypatch.setattr("common.backends.hf.HFBackend", StubHFBackend)
    wrapped = backend_for("model", "tok", "Qwen/Qwen2.5-0.5B-Instruct")
    assert isinstance(wrapped, StubHFBackend)
    assert (wrapped.spec.hf_id, wrapped.model, wrapped.tok) == ("Qwen/Qwen2.5-0.5B-Instruct", "model", "tok")
    with pytest.raises(ValueError, match=r"no models\.yaml entry"):
        backend_for("model", "tok", "someone/unknown-model")
