r"""Backend for a model behind an OpenAI-compatible chat API (Ollama, vLLM, LM Studio, OpenAI, ...).

Access level text_only (plan section 4.1): the server returns text, no token log-probs and no
next-token distribution. ``generate`` and ``chat`` work; ``score_next_token`` and
``hidden_states`` raise ``UnsupportedSignalError``. The HTTP part is ``common.openai_client``
(the client of #41), which needs only the standard library.

The model entry in ``configs/registry/models.yaml`` names the server::

    ollama-qwen0.5b:
      backend: openai_compat
      model_id: qwen2.5:0.5b
      endpoint: http://localhost:11434/v1

``$LLM_PROBLY_API_BASE_URL`` overrides ``endpoint`` (e.g. a server on another host), and the
key is read from ``$OPENAI_API_KEY`` (local servers accept any value).

Answers stop at the first newline, as on the hf backend, by sending ``"\n"`` (plus the
family's ``stop_strings``) as stop sequences. The chat-completions API has no ``top_k`` and no
``repetition_penalty``, so those two settings are not sent; ``ignored_params`` names them and
the cache meta records them next to ``generation_params``.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, Any

from common.backends.base import Generation, GenerationParams, UnsupportedSignalError
from common.capabilities import Signal
from common.models import model_signals
from common.openai_client import OpenAICompatibleClient

if TYPE_CHECKING:
    from common.models import ModelSpec

BASE_URL_ENV = "LLM_PROBLY_API_BASE_URL"
"""Environment variable that overrides the model entry's ``endpoint``."""

NEWLINE_STOP = "\n"


def text_only_generation(text: str) -> Generation:
    """A ``Generation`` that carries only the text (no token statistics from a text-only server).

    The token lists are empty. Callers must not read the log-prob fields of such a generation:
    the backend does not advertise ``TOKEN_LOGPROBS``, so the runner never selects a method that
    needs them, and the cache writer stores them as null for a backend without that signal.
    """
    return Generation(text=text, token_logprobs=[], token_entropies=[], token_logprobs_raw=[], token_entropies_raw=[])


class OpenAICompatBackend:
    """A model served behind an OpenAI-compatible ``/chat/completions`` endpoint."""

    ignored_params: frozenset[str] = frozenset({"top_k", "repetition_penalty"})
    """``GenerationParams`` fields the chat-completions API cannot apply."""

    def __init__(self, spec: ModelSpec, client: OpenAICompatibleClient) -> None:
        """Wrap a client for the model of ``spec``; ``load`` builds the client from the registry entry."""
        self.spec = spec
        self.client = client

    @classmethod
    def load(cls, spec: ModelSpec, *, timeout: float = 60.0, max_retries: int = 4) -> OpenAICompatBackend:
        """Build the client from the model entry (``model_id``, ``endpoint``); sends no request.

        Raises:
            ValueError: If the entry has no ``model_id`` or no endpoint is known.
        """
        if spec.model_id is None:
            msg = f"{spec.name} has no model_id (needed by backend openai_compat)"
            raise ValueError(msg)
        base_url = os.environ.get(BASE_URL_ENV) or spec.endpoint
        if not base_url:
            msg = f"{spec.name} has no endpoint; set it in models.yaml or ${BASE_URL_ENV}"
            raise ValueError(msg)
        client = OpenAICompatibleClient(
            model=spec.model_id, base_url=base_url, timeout=timeout, max_retries=max_retries
        )
        return cls(spec, client)

    def capabilities(self) -> frozenset[Signal]:
        """The model's signals (``common.models.model_signals``): text_only unless the entry says otherwise."""
        return model_signals(self.spec)

    def generate(
        self,
        prompt: str,
        params: GenerationParams,
        *,
        n: int,
        do_sample: bool,
        seed: int | None = None,
    ) -> list[Generation]:
        """``n`` answers to one user message (greedy, i.e. temperature 0, when ``do_sample`` is False).

        ``seed`` is passed on to the server (Ollama and vLLM honour it); the client gives each
        extra single request ``seed + i`` when the server ignores ``n``.
        """
        texts = self.client.chat(
            [{"role": "user", "content": prompt}],
            n=n,
            temperature=params.temperature if do_sample else 0.0,
            top_p=params.top_p if do_sample else None,
            max_tokens=params.max_new_tokens,
            seed=seed,
            stop=self._stop(),
        )
        return [text_only_generation(text) for text in texts]

    def chat(self, messages: list[dict[str, str]], params: GenerationParams) -> str:
        """The greedy reply to a conversation (stops at the first newline, like the hf backend)."""
        return self.client.chat(messages, n=1, temperature=0.0, max_tokens=params.max_new_tokens, stop=self._stop())[0]

    def score_next_token(self, messages: list[dict[str, str]], candidates: list[str]) -> dict[str, float]:  # noqa: ARG002
        """Not available: a chat API returns no next-token distribution."""
        raise UnsupportedSignalError(self.spec.name, Signal.FULL_DISTRIBUTION)

    def hidden_states(self, text: str) -> Any:  # noqa: ANN401, ARG002
        """Not available: a chat API returns no hidden states."""
        raise UnsupportedSignalError(self.spec.name, Signal.HIDDEN_STATES)

    def usage(self) -> dict[str, float]:
        """Requests, prompt/completion tokens and seconds so far (for the cost columns)."""
        return self.client.usage.snapshot()

    def _stop(self) -> list[str]:
        return [NEWLINE_STOP, *self.spec.stop_strings]
