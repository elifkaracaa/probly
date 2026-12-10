# Text-only backend for API-hosted models

`common/backends/openai_compat.py` runs a model that is served behind an **OpenAI-compatible
chat API** (Ollama, vLLM, LM Studio, llama.cpp server, OpenAI, OpenRouter, ...). It implements
the same `ModelBackend` protocol as the local `hf` backend (`common/backends/base.py`), so code
that talks to a backend does not need to know where the model runs. The HTTP part is
`common/openai_client.py` (the client of #41): standard library only, retries on rate limits,
timeouts and 5xx, and a fallback to one request per sample when the server ignores `n`.

This document covers access level (c), text only, which is implemented (#160) and benchmarked
(#161), and the design for level (b), APIs that return token log-probs, which is not
implemented.

## Access level

The server returns text only: no token log-probs, no next-token distribution, no hidden
states. The backend therefore provides the `text_only` signals (`TEXT`, `SAMPLE_TEXT`, `CHAT`;
defined in `common/capabilities.py`, assigned to the backend in `BACKEND_SIGNALS` in
`common/models.py`), and the runner selects only methods whose `requires` fit them.

| Backend method | Text-only backend |
|---|---|
| `generate(prompt, params, n, do_sample)` | greedy = temperature 0; sampling sends `temperature`, `top_p`, `n`, `seed`; `stop = ["\n", *stop_strings]`, so answers end at the first newline as on the hf backend |
| `chat(messages, params)` | greedy reply (follow-up turns for self-evaluation) |
| `score_next_token`, `hidden_states` | raise `UnsupportedSignalError` |
| `ignored_params` | `top_k`, `repetition_penalty`: not part of the chat-completions API, so not sent; the cache meta records them as `ignored_generation_params` next to `generation_params` |

A `Generation` from this backend carries the text and empty token lists. A cache written from
it stores the log-prob fields as `null` (not `ll_mean = 0.0`, which would read as "certain")
and `logprob_source: null`. On such rows `semantic_entropy` is marked failed
(`MissingLikelihoodsError` in `methods/_se_common.py`); discrete SE, the cluster shares, the
graph measures and lexical similarity work from the sample texts and the NLI cache.

Methods at this level (10): `lexical_similarity`, `discrete_semantic_entropy`,
`num_semantic_sets`, `eig_val_laplacian`, `deg_mat`, `eccentricity`, `largest_cluster_share`,
`greedy_cluster_share` (from the cache), and `verbalized_2s`, `p_true_empirical` (extra model
calls through `backend.chat` / `backend.generate`, with the shared rules in
`common/self_eval.py`, #159). `decomposed_semantic_entropy` is also text-only but opt-in.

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

Practical notes from the Ollama run (#161):

- **Ollama ignores `n`.** The client falls back to one request per sample, so a question costs
  11 requests (1 greedy + 10 samples): 2200 requests and 966 s (4.8 s/question) for
  TriviaQA-200 on a laptop CPU. A server that honours `n` (vLLM, OpenAI) needs 2 requests.
- **Sampling seed per question** is `42 + id * 11`, so a rerun against the same server and
  build gives the same samples.
- **The NLI step dominates on a laptop.** The answers come from the server, but the NLI
  matrix still runs locally: 1203 s (6.0 s/question) with `deberta-large` on 8 CIP cores.
  A small laptop is not enough for it; run the NLI step on CIP (`srun -p AMD -c 8`).
- **Precision.** A served model has no local dtype. `scripts/generate.py` writes
  `precision: null` for an `openai_compat` model, and `run_benchmark.cache_precision` skips the
  check for it ("server model, precision not applicable"). The Ollama cache in #161 was
  written before that change with a local script; it carries `precision: float32` as a
  placeholder, explained in its `precision_note`.

## Results: Ollama qwen2.5:0.5b, TriviaQA-200

Generated through `OpenAICompatBackend` with the same 200 questions (seed 42), prompt and
answer rules as the local caches; T 0.7, top_p 1.0, 32 tokens, 10 samples; `deberta-large`
NLI. Results in `results/ollama-qwen0.5b/triviaqa_200/` (#161). AUROC, higher is better:

| method | local HF Qwen2.5-0.5B | #41 (old API pipeline) | backend run [95% CI] |
|---|---|---|---|
| lexical_similarity | 0.757 | 0.699 | 0.694 [0.583, 0.789] |
| discrete_semantic_entropy | 0.751 | 0.603 | 0.758 [0.668, 0.841] |
| num_semantic_sets | 0.759 | – | 0.753 [0.664, 0.834] |
| eig_val_laplacian | 0.758 | – | 0.753 [0.668, 0.825] |
| deg_mat | 0.751 | – | 0.754 [0.666, 0.829] |
| eccentricity | 0.753 | – | 0.717 [0.609, 0.809] |
| largest_cluster_share | 0.738 | – | **0.759** [0.668, 0.841] |
| greedy_cluster_share | 0.758 | – | 0.754 [0.661, 0.837] |
| verbalized_2s | 0.584 | 0.438 | pending (#165) |
| p_true_empirical | 0.512 | 0.565 | pending (#165) |
| greedy accuracy | 19.0% | 23.5% | 18.0% |

Local HF = `results/qwen0.5b/triviaqa_200` (float32, Qwen's native sampling top_p 0.8,
top_k 20, repetition penalty 1.1).

- **The text-only methods work for an API-hosted model.** All 8 cache-based methods are tied
  with the best (paired bootstrap), with 0 failed rows. The six NLI-based ones are within
  ±0.02 of the local HF run.
- **Discrete SE improves over #41** (0.603 → 0.758) while lexical similarity does not change
  (0.699 → 0.694). A plausible cause is the sample temperature (0.7 here, 1.0 in #41); this
  was not tested.
- Eccentricity and lexical similarity are below the local run (0.717 vs 0.753, 0.694 vs
  0.757), but inside their intervals. A paired test across the two caches is not possible,
  because the answers and labels differ.
- #41's table listed the local discrete SE as 0.744. That is the local `semantic_entropy`
  value; the discrete SE on main is 0.751.
- **This is not an equivalence test.** Ollama serves a 4-bit quantized build, `top_k` and
  `repetition_penalty` are left to Ollama's defaults, and the local cache used Qwen's native
  sampling. The served model has its own id (`ollama-qwen0.5b`) and its own profile, and its
  results are never pooled with the HF model's.
- The two self-evaluation rows of #41 used the rules from before #147 (unparsed judgments
  counted as False, only the first number of a confidence reply read) and are not current
  results. The backend run fills them once the plugins go through the backend (#165).

## Adding a logprobs API later (access level b, design only)

Many servers return token log-probs on the same chat-completions endpoint: the request takes
`logprobs: true` and `top_logprobs: k`, and each choice carries, per generated token, the token
string, its log-prob and the `k` most likely alternatives. OpenAI caps `k` at 20 and reports
tokens outside the top 20 as `-9999.0`. Ollama's native API documents `logprobs` /
`top_logprobs` (0–20); its OpenAI-compatible endpoint has to be checked for the installed
version. vLLM and llama.cpp server return them too. OpenAI's reasoning models refuse
`logprobs`. Support varies by server and model, so the design does not assume it.

### Signals and capabilities

Level (b) adds two signals to `text_only` (`common/capabilities.py`, plan 4.1):

- `TOKEN_LOGPROBS`: the log-prob of every generated token.
- `TOP_LOGPROBS`: the top-k alternatives at each generated position, with the `k` the server
  actually returned.

The backend advertises them **only after a probe**: `capabilities()` sends one short request
with `logprobs: true, top_logprobs: k` and adds the signals only if the reply contains them.
Some servers accept the parameter and silently return nothing. The model entry opts in:

```yaml
vllm-qwen0.5b:
  backend: openai_compat
  model_id: Qwen/Qwen2.5-0.5B-Instruct
  endpoint: http://localhost:8000/v1
  logprobs: 20          # requested top_logprobs; absent = text only
```

No new backend class is needed. `openai_compat` with `logprobs` set is level (b), and without
it level (c). A model entry can already override its backend's signals (`signals:` in
`common/models.py`), but for level (b) the probe decides, not the entry alone: a wrong entry
would make log-prob methods read empty fields. `FULL_DISTRIBUTION`, `PROMPT_SCORING` and
`HIDDEN_STATES` stay white-box only.

### Changes in the backend and the cache

- `generate()` sends `logprobs: true` (and `top_logprobs` when set) and fills the token lists
  of each `Generation`, for the greedy answer and for every sample. With `n > 1` each choice
  carries its own log-probs; on Ollama each sample is a separate request anyway.
- The cache writer then fills the same v3 log-prob fields that the hf backend fills, so
  the cache-reading methods need no change. Token ids stay empty, because APIs return token
  strings.
- The meta records `logprob_source: "api"` and `top_logprobs: k`. These values come from the
  **served** model: possibly quantized, and, depending on the server, before or after
  temperature and top-p. That is the API counterpart of G1, and the server's behaviour is
  checked and noted per server in the model entry. API log-probs are never pooled with the
  `raw` or `processed` values of an hf cache.
- Stop handling stays as it is: the token list ends where the server stopped, at the newline.

### Methods it unlocks

| Method | How it would run at level (b) | Condition |
|---|---|---|
| `msp`, `likelihood_mean` | sum / mean of the greedy answer's token log-probs | `TOKEN_LOGPROBS` |
| `semantic_entropy` | cluster mass from each sample's log-likelihood | `TOKEN_LOGPROBS` on every sample |
| `cocoa_msp` | msp × (1 − mean similarity), as now | `TOKEN_LOGPROBS` + NLI cache |
| `mean_token_entropy` | entropy over the top-k only, a truncated lower bound | `TOP_LOGPROBS`; reported as a separate approximate variant, not as the white-box method |
| `p_true_zeroshot`, `p_true_brainstorm`, `cocoa_p_true` | a one-token greedy reply with `top_logprobs`; P(A)/(P(A)+P(B)) from the option strings in the top-k | `TOP_LOGPROBS`; checked per model by coverage, see below |

p(True) needs care. Chat APIs generally do not let a request prefill the assistant turn, so
the prompt cannot end in `" ("` as in the hf prompt-scoring path. The reply's first token
has to be matched against the option strings (`A`, ` A`, `(A`, ...). If neither option is in
the top-k, the row is failed; if only one is, the other is bounded by the smallest returned
log-prob, and the row is failed under the coverage floor of `HFSelfEvaluator`. This is a
different prompt mode from `plain_ab`, so it is recorded as its own mode and has to pass the
level-2 checks (coverage ≥ 0.9, sanity AUROC > 0.8) per served model before it is used.

With the four direct methods, an API model with log-probs reaches 14 non-opt-in methods
instead of 10. The p(True) ones count only where the probe and the level-2 checks pass.

### What it takes

1. `openai_client.py`: pass `logprobs` / `top_logprobs`; parse `choices[i].logprobs.content`.
2. `openai_compat.py`: the probe in `capabilities()`, fill the token lists, record the
   source in the meta.
3. `common/models.py`: the signals of an `openai_compat` model depend on the probe result
   instead of the fixed `BACKEND_SIGNALS` entry.
4. p(True) through `TOP_LOGPROBS`: a new mode in `common/self_eval.py`, using the same option
   rules as the hf path.
5. Tests against the fake HTTP server of `tests/test_openai_compat_backend.py`: a payload with
   log-probs fills the fields; a server that drops them leaves the signals off; options missing
   from the top-k give failed rows.
6. One validation run (for example vLLM with Qwen2.5-0.5B-Instruct in float32, whose
   log-probs can be compared token by token with the hf backend's raw values) before any
   level-3 claim.

The selector and the API need no change: the fallback rule (plan 4.3) already restricts to
the methods that fit the backend's signals, and a served model keeps its own profile.

## From #41 to this backend (conflict list)

The first text-only backend was #41 (branch `f2-text-only-backend`, by Person F). It was closed unmerged on
30 Nov (`docs/decisions.md`, 28 Nov) and kept as a next step in #133. This section records why it could not
be merged as it was and how each point was resolved.

**Textual conflicts** (`git merge-tree` of the branch against main):

| Checked against | Main ahead by | Conflicting files |
|---|---|---|
| main `8b917a43` (3 Dec) | 95 commits | `common/nli_matrix.py` |
| main `fef6ee54` (5 Dec) | 170 commits | `common/nli_matrix.py`, `methods/_se_common.py` |

- `common/nli_matrix.py`: the branch let `se_and_dse` take `samples_ll_mean=None` and return `nan` for SE.
  Main had changed the same lines (role codes and docstrings, shared NLI rule helpers, cache-miss logging).
- `methods/_se_common.py` (new on 5 Dec): Person C's semantic PR (`174f50d5`, "SE fails without likelihoods,
  discrete SE works", with the semantic checks and results keyed by the semantic setup).
- Resolution: both files are main's versions. The branch's NaN change and its NaN test were dropped.

**Merged cleanly but had to change:**

| # | Problem on the branch | Resolution |
|---|---|---|
| 1 | 23 "F2" role codes in docstrings, comments and both commit subjects | removed; one new commit without role code (rebase, 6 Dec) |
| 2 | SE returned `nan` on rows without likelihoods, stored as `failed=False`; `json.dump` writes `NaN` (invalid JSON); against CONTRACT rule 3 | already fixed on main: `MissingLikelihoodsError` in `methods/_se_common.py` marks the row failed, discrete SE uses equal weights |
| 3 | Two extra registry entries `verbalized_2s_api`, `p_true_empirical_api` (22 instead of 20, against the unchanged-cost check of the capabilities PR) | dropped in #160; since #165 the existing methods call `backend.chat()` (`common/self_eval.py`) |
| 4 | A parallel pipeline (`generate_api.py`, `score_api_cache.py`, `common/text_only.py`) beside `generate.py`, with self-eval rules from before #147 | removed in #160; generation dispatches through `load_backend` and `models.yaml` (`backend: openai_compat`) |
| 5 | v2-style cache meta for the Ollama cache | cache regenerated through the backend as v3 (log-prob fields `null`, `logprob_source: null`) |
| 6 | Only 4 methods scored on the Ollama cache | 8 text-only methods through the normal runner (results above); `verbalized_2s` and `p_true_empirical` run through `backend.chat()` since #165, their Ollama results are still to add |
| 7 | `docs/positioning.md` listed #39 and #41 as open; #133 said the branch was up to date with main | `positioning.md` updated; the state is recorded here and on #133 |

What was kept from #41: the standard-library client (`common/openai_client.py`) and the access-level idea.

## Still to come

- **Self-evaluation on the Ollama model:** #165 runs `verbalized_2s` and `p_true_empirical`
  through the backend and lets `run_benchmark` load API backends. After it is merged, both
  methods are run on `ollama-qwen0.5b` (and on the new families) in a follow-up results PR.

Generation for a served model now goes through `scripts/generate.py`, which loads the backend
named by the model entry (`load_backend`):

```bash
uv run python -m scripts.generate --model ollama-qwen0.5b --n 200
```

The Ollama cache in #161 was made with a local script before this was on main; it has the
same layout, so it was not regenerated.
