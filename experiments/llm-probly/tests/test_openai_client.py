"""Tests for the OpenAI-compatible chat client (common/openai_client.py, from #41).

A local mock ``/v1/chat/completions`` server runs in a background thread: no network.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import threading
from typing import Any

from common.openai_client import APIError, OpenAICompatibleClient
import pytest

Responder = Callable[[list[dict[str, str]], int, dict[str, Any]], str]


class MockServer:
    """Mock ``/v1/chat/completions`` endpoint running in a background thread."""

    def __init__(
        self,
        responder: Responder,
        *,
        honour_n: bool = True,
        fail_first: int = 0,
        fail_status: int = 429,
    ):
        self.responder, self.honour_n = responder, honour_n
        self.fail_first, self.fail_status = fail_first, fail_status
        self.requests: list[dict[str, Any]] = []
        mock = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                mock.requests.append(payload)
                if len(mock.requests) <= mock.fail_first:
                    return self._send(mock.fail_status, {"error": {"message": "mock failure"}})
                n = int(payload.get("n", 1)) if mock.honour_n else 1
                choices = [
                    {
                        "index": i,
                        "message": {
                            "role": "assistant",
                            "content": mock.responder(payload["messages"], i, payload),
                        },
                    }
                    for i in range(n)
                ]
                return self._send(
                    200,
                    {
                        "choices": choices,
                        "usage": {"prompt_tokens": 10, "completion_tokens": n},
                    },
                )

            def _send(self, status: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(status)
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


def quiz(messages: list[dict[str, str]], index: int, payload: dict[str, Any]) -> str:
    """Fake model: always "Paris", except varied samples for the "hardest" question."""
    if "hardest" in messages[0]["content"] and payload["temperature"] > 0:
        return ["Zork", "Blip", "Quux"][(payload.get("seed", 0) + index) % 3]
    return "Paris"


@pytest.fixture
def server() -> Iterator[MockServer]:
    s = MockServer(quiz)
    yield s
    s.close()


def client_for(s: MockServer, max_retries: int = 4) -> OpenAICompatibleClient:
    return OpenAICompatibleClient(model="mock", base_url=s.base_url, backoff=0.0, max_retries=max_retries)


def test_chat_uses_n_in_one_request(server: MockServer) -> None:
    client = client_for(server)
    assert client.chat([{"role": "user", "content": "x"}], n=5, temperature=1.0) == ["Paris"] * 5
    assert len(server.requests) == 1
    assert server.requests[0]["n"] == 5
    assert client.supports_n is True
    assert client.usage.snapshot()["completion_tokens"] == 5


def test_chat_falls_back_when_server_ignores_n() -> None:
    s = MockServer(quiz, honour_n=False)
    try:
        client = client_for(s)
        out = client.chat([{"role": "user", "content": "hardest"}], n=4, temperature=1.0, seed=0)
        client.chat([{"role": "user", "content": "x"}], n=2, temperature=1.0)
    finally:
        s.close()
    assert len(out) == 4
    assert len(set(out)) > 1
    assert client.supports_n is False
    assert [r.get("seed") for r in s.requests[1:4]] == [1, 2, 3]
    assert len(s.requests) == 6  # second call no longer tries n


@pytest.mark.parametrize(
    ("fail_first", "status", "max_retries", "ok"),
    [(2, 429, 3, True), (9, 503, 1, False)],
)
def test_chat_retries(fail_first: int, status: int, max_retries: int, ok: bool) -> None:
    s = MockServer(quiz, fail_first=fail_first, fail_status=status)
    try:
        client = client_for(s, max_retries=max_retries)
        if ok:
            assert client.chat([{"role": "user", "content": "x"}]) == ["Paris"]
        else:
            with pytest.raises(APIError, match="giving up"):
                client.chat([{"role": "user", "content": "x"}])
    finally:
        s.close()


def test_chat_does_not_retry_auth_error() -> None:
    s = MockServer(quiz, fail_first=5, fail_status=401)
    try:
        with pytest.raises(APIError, match="HTTP 401"):
            client_for(s, max_retries=3).chat([{"role": "user", "content": "x"}])
    finally:
        s.close()
    assert len(s.requests) == 1


def test_chat_rejects_bad_n() -> None:
    with pytest.raises(ValueError, match="n must be"):
        OpenAICompatibleClient(model="m", base_url="http://127.0.0.1:1/v1").chat([], n=0)


def test_client_reads_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_BASE_URL", "http://example.test/v1/")
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    client = OpenAICompatibleClient(model="m")
    assert (client.base_url, client.api_key) == ("http://example.test/v1", "sk-test")


def test_chat_sends_top_p_only_when_given(server: MockServer) -> None:
    client = client_for(server)
    client.chat([{"role": "user", "content": "x"}], temperature=0.7, top_p=0.9)
    client.chat([{"role": "user", "content": "x"}])
    assert server.requests[0]["top_p"] == 0.9
    assert "top_p" not in server.requests[1]
