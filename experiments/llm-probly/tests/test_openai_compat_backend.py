"""Tests for the OpenAI-compatible backend (common/backends/openai_compat.py).

A fake ``/v1/chat/completions`` server runs in a background thread: no network, no model.
"""

from __future__ import annotations

import dataclasses
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import TYPE_CHECKING, Any

from common.backends import GenerationParams, UnsupportedSignalError, ignored_params, load_backend
from common.backends.openai_compat import BASE_URL_ENV, OpenAICompatBackend
from common.capabilities import Signal, signals_for
from common.models import get_model
from common.openai_client import APIError, OpenAICompatibleClient
import pytest

if TYPE_CHECKING:
    from collections.abc import Iterator

SPEC = get_model("ollama-qwen0.5b")
PARAMS = GenerationParams()  # project defaults: T 0.7, top_p 1.0, top_k 0, rep 1.0, 32 tokens


class FakeServer:
    """Answers every request with ``"<reply> <i>"`` per choice and records the request bodies."""

    def __init__(self, reply: str = "Paris", *, honour_n: bool = True) -> None:
        self.requests: list[dict[str, Any]] = []
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(payload)
                n = int(payload.get("n", 1)) if honour_n else 1
                choices = [{"index": i, "message": {"role": "assistant", "content": f"{reply} {i}"}} for i in range(n)]
                data = json.dumps({"choices": choices, "usage": {"prompt_tokens": 5, "completion_tokens": n}}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, format: str, *args: object) -> None:  # noqa: A002 (name from BaseHTTPRequestHandler)
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    @property
    def base_url(self) -> str:
        host, port = self.server.server_address[:2]
        return f"http://{host}:{port}/v1"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def server() -> Iterator[FakeServer]:
    s = FakeServer()
    yield s
    s.close()


def backend_for(s: FakeServer, **spec_changes: Any) -> OpenAICompatBackend:  # noqa: ANN401
    client = OpenAICompatibleClient(model=SPEC.model_id or "", base_url=s.base_url, backoff=0.0, max_retries=0)
    return OpenAICompatBackend(dataclasses.replace(SPEC, **spec_changes), client)


def test_capabilities_are_text_only():
    b = OpenAICompatBackend.load(SPEC)
    assert b.capabilities() == signals_for("text_only")
    assert Signal.TOKEN_LOGPROBS not in b.capabilities()


def test_greedy_generation_sends_temperature_zero_and_the_newline_stop(server: FakeServer):
    [gen] = backend_for(server).generate("Capital of France?", PARAMS, n=1, do_sample=False)
    [req] = server.requests
    assert req["model"] == "qwen2.5:0.5b"
    assert req["messages"] == [{"role": "user", "content": "Capital of France?"}]
    assert req["temperature"] == 0.0
    assert req["max_tokens"] == PARAMS.max_new_tokens
    assert req["stop"] == ["\n"]
    assert "top_p" not in req  # greedy: no sampling filter
    assert gen.text == "Paris 0"
    assert gen.token_logprobs == gen.token_logprobs_raw == gen.token_entropies == []


def test_sampling_sends_temperature_top_p_n_and_seed(server: FakeServer):
    gens = backend_for(server).generate("Q?", PARAMS.with_overrides(top_p=0.9), n=3, do_sample=True, seed=42)
    [req] = server.requests  # the server honours n: one request
    assert (req["temperature"], req["top_p"], req["n"], req["seed"]) == (0.7, 0.9, 3, 42)
    assert [g.text for g in gens] == ["Paris 0", "Paris 1", "Paris 2"]


def test_sampling_falls_back_to_single_requests_when_n_is_ignored():
    s = FakeServer(honour_n=False)
    try:
        gens = backend_for(s).generate("Q?", PARAMS, n=3, do_sample=True, seed=7)
    finally:
        s.close()
    assert len(gens) == 3
    assert [r.get("seed") for r in s.requests] == [7, 8, 9]  # one seed per extra sample


def test_top_k_and_repetition_penalty_are_never_sent_and_are_recorded_as_ignored(server: FakeServer):
    params = PARAMS.with_overrides(top_k=20, repetition_penalty=1.1)
    backend_for(server).generate("Q?", params, n=2, do_sample=True)
    assert not {"top_k", "repetition_penalty"} & set(server.requests[0])
    assert ignored_params("openai_compat") == OpenAICompatBackend.ignored_params == {"top_k", "repetition_penalty"}


def test_family_stop_strings_are_sent(server: FakeServer):
    backend_for(server, stop_strings=("<|im_end|>",)).generate("Q?", PARAMS, n=1, do_sample=False)
    assert server.requests[0]["stop"] == ["\n", "<|im_end|>"]


def test_chat_returns_the_greedy_reply(server: FakeServer):
    messages = [
        {"role": "user", "content": "Q?"},
        {"role": "assistant", "content": "Paris"},
        {"role": "user", "content": "How confident are you?"},
    ]
    assert backend_for(server).chat(messages, PARAMS) == "Paris 0"
    assert server.requests[0]["messages"] == messages
    assert server.requests[0]["temperature"] == 0.0


def test_usage_counts_requests_and_tokens(server: FakeServer):
    b = backend_for(server)
    b.generate("Q?", PARAMS, n=2, do_sample=True)
    assert b.usage()["requests"] == 1
    assert b.usage()["completion_tokens"] == 2


@pytest.mark.parametrize(
    ("call", "signal"),
    [
        (lambda b: b.score_next_token([{"role": "user", "content": "Q?"}], ["A", "B"]), Signal.FULL_DISTRIBUTION),
        (lambda b: b.hidden_states("Q?"), Signal.HIDDEN_STATES),
    ],
)
def test_signals_a_chat_api_lacks_raise(call: Any, signal: Signal):  # noqa: ANN401
    with pytest.raises(UnsupportedSignalError) as err:
        call(OpenAICompatBackend.load(SPEC))
    assert err.value.signal is signal


def test_load_backend_builds_the_client_from_the_registry_without_a_request(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv(BASE_URL_ENV, raising=False)
    b = load_backend("ollama-qwen0.5b", device="mps", precision="float16")  # both ignored: the server decides
    assert isinstance(b, OpenAICompatBackend)
    assert (b.client.model, b.client.base_url) == ("qwen2.5:0.5b", "http://localhost:11434/v1")
    assert b.usage()["requests"] == 0


def test_environment_overrides_the_endpoint(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv(BASE_URL_ENV, "http://gpu-box:8000/v1/")
    assert OpenAICompatBackend.load(SPEC).client.base_url == "http://gpu-box:8000/v1"


@pytest.mark.parametrize(("change", "match"), [({"model_id": None}, "model_id"), ({"endpoint": None}, "endpoint")])
def test_load_refuses_an_incomplete_entry(monkeypatch: pytest.MonkeyPatch, change: dict[str, Any], match: str):
    monkeypatch.delenv(BASE_URL_ENV, raising=False)
    with pytest.raises(ValueError, match=match):
        OpenAICompatBackend.load(dataclasses.replace(SPEC, **change))


def test_unreachable_server_gives_a_clear_error():
    s = FakeServer()
    url = s.base_url
    s.close()  # nothing listens on this port any more
    client = OpenAICompatibleClient(model="m", base_url=url, backoff=0.0, max_retries=1, timeout=2.0)
    with pytest.raises(APIError, match="connection error"):
        OpenAICompatBackend(SPEC, client).generate("Q?", PARAMS, n=1, do_sample=False)
