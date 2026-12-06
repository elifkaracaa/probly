# Text-only backend for API-hosted models

`common/backends/openai_compat.py` runs a model that is served behind an **OpenAI-compatible
chat API** (Ollama, vLLM, LM Studio, llama.cpp server, OpenAI, OpenRouter, ...). It implements
the same `ModelBackend` protocol as the local `hf` backend (`common/backends/base.py`), so code
that talks to a backend does not need to know where the model runs. The HTTP part is
`common/openai_client.py` (the client of #41): standard library only, retries on rate limits,
timeouts and 5xx, and a fallback to one request per sample when the server ignores `n`.

## Access level

The server returns text only: no token log-probs, no next-token distribution, no hidden
states. The backend therefore provides the `text_only` signals (`TEXT`, `SAMPLE_TEXT`, `CHAT`;
`common/capabilities.py`), and the runner selects only methods whose `requires` fit them.

| Backend method | Text-only backend |
|---|---|
| `generate(prompt, params, n, do_sample)` | greedy = temperature 0; sampling sends `temperature`, `top_p`, `n`, `seed`; `stop = ["\n", *stop_strings]`, so answers end at the first newline as on the hf backend |
| `chat(messages, params)` | greedy reply (follow-up turns for self-evaluation) |
| `score_next_token`, `hidden_states` | raise `UnsupportedSignalError` |
| `ignored_params` | `top_k`, `repetition_penalty`: not part of the chat-completions API, so not sent; the cache meta records them next to `generation_params` |

A `Generation` from this backend carries the text and empty token lists. A cache written from
it must store the log-prob fields as `null` (not `ll_mean = 0.0`, which would read as
"certain"). On such rows `semantic_entropy` is marked failed (`MissingLikelihoodsError` in
`methods/_se_common.py`); discrete SE, the cluster shares, the graph measures and lexical
similarity work from the sample texts and the NLI cache.

## Using it

The model's entry in `configs/registry/models.yaml` names the server:

```yaml
ollama-qwen0.5b:
  backend: openai_compat
  model_id: qwen2.5:0.5b
  endpoint: http://localhost:11434/v1
```

```python
from common.backends import load_backend

backend = load_backend("ollama-qwen0.5b")  # builds the client, sends no request
answers = backend.generate("Question: ...", params, n=10, do_sample=True, seed=42)
```

`$LLM_PROBLY_API_BASE_URL` overrides `endpoint` (a server on another host); the key is read from
`$OPENAI_API_KEY` (local servers accept any value). `backend.usage()` returns requests, tokens
and seconds for the cost columns.

Local Ollama on a laptop CPU:

```bash
ollama pull qwen2.5:0.5b
ollama serve   # old GPUs: OLLAMA_VULKAN=0 GGML_VK_VISIBLE_DEVICES="" CUDA_VISIBLE_DEVICES=-1 ollama serve
```

## Still to come

- **Generation through `scripts/generate.py`** by the `backend:` field of the model entry
  (dispatch, plan item 2 / Day 5), writing a v3 cache with `null` log-prob fields.
- **Self-evaluation through the backend:** `verbalized_2s` and `p_true_empirical` run on any
  backend with the shared, torch-free rules of `common/self_eval.py`
  (`verbalized_confidence` uses `backend.chat`, `sampled_judgments` uses `backend.generate`).
- **Logprobs-only APIs** (access level b: `TOKEN_LOGPROBS`, `TOP_LOGPROBS`) are design only; a
  backend for them would advertise those signals and fill the log-prob fields.

## Reference: #41's numbers (qwen2.5:0.5b via Ollama, TriviaQA-200)

From the earlier parallel API pipeline (`f2-text-only-backend`), kept here for the comparison
with the backend run. They are not current results:

| Method | AUROC (API, #41) | AUROC (local HF Qwen2.5-0.5B-Instruct) |
|---|---|---|
| Lexical similarity | 0.699 | 0.757 |
| Discrete SE | 0.603 | 0.744 |
| Verbalized 2S | 0.438 | 0.584 |
| Empirical p(True) | 0.565 | 0.518 |

The two self-evaluation rows used the rules from before #147 (unparsed judgments counted as
False; only the first number of a confidence reply read), so they will change. Ollama serves a
4-bit quantized build with its own sampling defaults, so the API run is not an equivalence test
of the local run: the claim is that the text-only methods work for API-hosted models, not that
they reproduce the local numbers.
