"""Tests for the verbalized-confidence and empirical p(True) plugins, with stubs instead of a model.

No model is loaded. ``common.verbalized.verbalized_2s`` (the HF function the scripts use) is tested with a stub
sampler; the plugins run through a backend, so they get a fake backend that returns fixed replies, and the tests
check what the plugins add (score contract, failed rows, seeds, result fields).
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

from common import verbalized
from methods import p_true_empirical, verbalized_2s
import numpy as np
import pytest
import torch

if TYPE_CHECKING:
    from transformers import PreTrainedModel, PreTrainedTokenizerBase

MODEL = cast("PreTrainedModel", object())
TOKENIZER = cast("PreTrainedTokenizerBase", object())
FAKE_LM = cast(
    "PreTrainedModel", SimpleNamespace(device=torch.device("cpu"), dtype=torch.float32)
)  # the empirical plugin stores both


def make_rows(n: int = 3) -> list[dict[str, Any]]:
    """Return ``n`` cached rows."""
    return [{"id": i, "model": "fake-model", "question": f"Q{i}?", "greedy_answer": f"A{i}"} for i in range(n)]


class StubSampler:
    """Stand-in for HFTextGenerationSampler: always replies with ``reply`` and records how it was used."""

    reply = ""
    instances: list[StubSampler] = []  # noqa: RUF012

    def __init__(self, model: object, tok: object, **kwargs: Any) -> None:  # noqa: ANN401
        self.model = model
        self.tok = tok
        self.kwargs = kwargs
        self.chats: list = []
        StubSampler.instances.append(self)

    def __call__(self, chats: list) -> SimpleNamespace:
        self.chats = chats
        return SimpleNamespace(tensor=SimpleNamespace(text=np.array([[StubSampler.reply]], dtype=object)))


@pytest.fixture
def stub_sampler(monkeypatch):
    StubSampler.instances = []
    monkeypatch.setattr(verbalized, "HFTextGenerationSampler", StubSampler)
    return StubSampler


def test_verbalized_2s_reads_the_number_in_the_reply(stub_sampler):
    stub_sampler.reply = "85"
    confidence, failed, reply = verbalized.verbalized_2s(MODEL, TOKENIZER, "Q?", "A")
    assert confidence == pytest.approx(0.85)
    assert failed is False
    assert reply == "85"


def test_verbalized_2s_unreadable_reply_is_failed_with_confidence_zero(stub_sampler):
    stub_sampler.reply = "I am not sure"
    confidence, failed, reply = verbalized.verbalized_2s(MODEL, TOKENIZER, "Q?", "A")
    assert confidence == 0.0
    assert failed is True
    assert reply == "I am not sure"


def test_verbalized_2s_asks_in_a_chat_and_decodes_greedily(stub_sampler):
    stub_sampler.reply = "7"
    verbalized.verbalized_2s(MODEL, TOKENIZER, "Q?", "A", scale=10)
    sampler = stub_sampler.instances[0]
    assert sampler.chats == [
        [
            {"role": "user", "content": "Q?"},
            {"role": "assistant", "content": "A"},
            {"role": "user", "content": verbalized.ASK[10]},
        ]
    ]
    assert sampler.kwargs["do_sample"] is False
    assert sampler.kwargs["num_samples"] == 1


def test_verbalized_2s_ask_replaces_the_default_question(stub_sampler):
    stub_sampler.reply = "3"
    confidence, _, _ = verbalized.verbalized_2s(MODEL, TOKENIZER, "Q?", "A", scale=10, ask=verbalized.ASK_ANCHORED)
    assert confidence == pytest.approx(0.3)
    assert stub_sampler.instances[0].chats[0][-1]["content"] == verbalized.ASK_ANCHORED


class FakeBackend:
    """Stand-in for a ModelBackend, passed as the model as the runner does for a text-only model."""

    spec = SimpleNamespace(generation={"temperature": 0.7, "top_p": 0.8, "top_k": 20, "repetition_penalty": 1.1})
    ignored_params = frozenset()
    model: Any = None  # an HFBackend has the local model here; a text-only backend has none

    def __init__(self, chat_replies: dict[str, str] | None = None, judgments: list[list[str]] | None = None) -> None:
        self.chat_replies = chat_replies or {}  # first user message -> reply
        self.judgments = judgments or []  # the replies of each generate call, in order
        self.chats: list[tuple] = []
        self.generations: list[tuple] = []

    def chat(self, messages: list[dict[str, str]], params: Any) -> str:  # noqa: ANN401
        self.chats.append((messages, params))
        return self.chat_replies[messages[0]["content"]]

    def generate(self, prompt: str, params: Any, *, n: int, do_sample: bool) -> list[SimpleNamespace]:  # noqa: ANN401
        self.generations.append((prompt, params, n, do_sample))
        return [SimpleNamespace(text=text) for text in self.judgments[len(self.generations) - 1]]


def test_verbalized_plugin_needs_the_model():
    with pytest.raises(ValueError, match="needs the model"):
        verbalized_2s.score(make_rows())


def test_verbalized_plugin_uncertainty_is_one_minus_confidence():
    backend = FakeBackend(chat_replies={"Q0?": "90", "Q1?": "no idea", "Q2?": "0"})
    result = verbalized_2s.score(make_rows(), model=cast("PreTrainedModel", backend))
    assert result["uncertainty"] == pytest.approx([0.1, 1.0, 1.0])
    assert result["failed"] == [False, True, False]  # a stated 0 is a valid answer, not a failure
    assert result["replies"] == ["90", "no idea", "0"]
    assert result["ids"] == [0, 1, 2]
    assert result["method"] == "verbalized_2s"
    assert result["model"] == "fake-model"
    assert result["scale"] == 100
    assert result["probability"] is True
    assert result["model_calls_per_question"] == 1
    assert result["seconds_per_question"] >= 0.0
    messages, params = backend.chats[0]
    assert messages[-1]["content"] == verbalized.ASK[100]
    assert (params.max_new_tokens, params.repetition_penalty) == (8, 1.1)  # registry settings + 8 tokens
    assert result["call_settings"]["generation_params"]["max_new_tokens"] == 8
    assert result["call_settings"]["generation_params"]["num_samples"] == 1  # one reply per question
    assert result["call_settings"]["ignored_params"] == []


def test_empirical_plugin_needs_the_model():
    with pytest.raises(ValueError, match="needs the model"):
        p_true_empirical.score(make_rows(), tok=TOKENIZER)


def test_empirical_p_true_is_the_share_of_true_judgments():
    replies = [
        ["True"] * 8 + ["False"] * 2,  # p = 0.8, uncertainty 0.2
        ["(A)", "(B)", "B", "maybe"],  # 1 True of 3 readable replies; "maybe" is not counted as False
        ["False"] * 10,  # p = 0, a valid answer
    ]
    backend = FakeBackend(judgments=replies)
    result = p_true_empirical.score(make_rows(), model=cast("PreTrainedModel", backend))
    assert result["uncertainty"] == pytest.approx([0.2, 1 - 1 / 3, 1.0])
    assert result["failed"] == [False, False, False]
    assert result["parsed_fraction"] == pytest.approx([1.0, 0.75, 1.0])
    assert result["replies"] == replies
    assert [(n, do_sample) for _, _, n, do_sample in backend.generations] == [(10, True)] * 3
    assert result["method"] == "p_true_empirical"
    assert result["model"] == "fake-model"
    assert result["probability"] is True
    assert result["model_calls_per_question"] == 10
    assert result["implementation"] == "common.self_eval.sampled_judgments (backend)"
    assert "seed" not in result  # torch's seed does not reach a backend without a local model
    settings = result["call_settings"]["generation_params"]
    assert (settings["temperature"], settings["top_k"], settings["max_new_tokens"], settings["num_samples"]) == (
        1.0,
        20,
        3,
        10,
    )
    assert "device" not in result  # no local model object
    assert result["ids"] == [0, 1, 2]
    assert result["seconds_per_question"] >= 0.0


def test_empirical_no_readable_reply_is_failed_with_uncertainty_one():
    backend = FakeBackend(judgments=[["maybe", "", "I think so"], ["True", "True"]])
    result = p_true_empirical.score(make_rows(2), model=cast("PreTrainedModel", backend))
    assert result["uncertainty"] == pytest.approx([1.0, 0.0])
    assert result["failed"] == [True, False]
    assert result["parsed_fraction"] == pytest.approx([0.0, 1.0])


def test_empirical_unreadable_replies_are_not_counted_as_false():
    # 4 True, 1 False, 5 unreadable: p(True) = 4/5, not 4/10
    replies = [["A"] * 4 + ["B"] + ["..."] * 5]
    result = p_true_empirical.score(make_rows(1), model=cast("PreTrainedModel", FakeBackend(judgments=replies)))
    assert result["uncertainty"] == pytest.approx([0.2])
    assert result["failed"] == [False]
    assert result["replies"] == replies


def test_empirical_samples_every_question_with_its_own_seed(monkeypatch):
    seeds: list[int] = []
    monkeypatch.setattr(p_true_empirical.torch, "manual_seed", seeds.append)
    p_true_empirical.score(make_rows(3), model=cast("PreTrainedModel", FakeBackend(judgments=[["A"]] * 3)))
    assert seeds == [42, 43, 44]


def test_empirical_stores_where_a_local_model_ran():
    backend = FakeBackend(judgments=[["A"]])
    backend.model = FAKE_LM  # an HFBackend has the local model as .model
    result = p_true_empirical.score(make_rows(1), model=cast("PreTrainedModel", backend))
    assert result["device"] == "cpu"
    assert result["dtype"] == "float32"
    assert result["seed"] == 42
