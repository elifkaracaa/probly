# Model backends and generation

Design and status of the model interface (plan section 4.1, issues G1 to G4). Built so far: the model
registry (`configs/registry/models.yaml`, `common/models.py`), the backend protocol and the Hugging Face backend
(`common/backends/`), and cache v3 in `scripts/generate.py`.

## Why

Today every model-facing script loads the model itself and keeps its own list of model ids
(`scripts/generate.py`, `scripts/bench_self_eval.py`, `scripts/c4_verbalized_prompt.py`, `api/scoring.py`).
Generation also has four problems that matter as soon as we add other model families:

| ID | Problem | Where |
|---|---|---|
| G1 | Token log-probs and entropies come from the processed scores (after temperature, top-k, top-p and repetition penalty), not from the model's own distribution. | `common/generation.py` (`compute_transition_scores(..., normalize_logits=True)` on `out.scores`) |
| G2 | Only the temperature is set. top-p, top-k and the repetition penalty come from each model's `generation_config`, so Qwen samples with top_p 0.8, top_k 20, penalty 1.1 and SmolLM2 with none. Scores are not comparable across families. | `common/generation.py` `stop_at_newline_config` |
| G3 | The chat-template string is tokenized again with special tokens, which adds a second BOS for templates that already contain one (Llama 3, Gemma). No effect on Qwen. | `common/generation.py` (`tok([text])`), `src/probly/representer/sampler/huggingface.py` |
| G4 | No fallback for tokenizers without a chat template, and no way to pass template options such as Qwen3's `enable_thinking`. | `common/generation.py`, `common/verbalized.py`, `HFSelfEvaluator` |

## What LM-Polygraph does

Checked in `IINemo/lm-polygraph` at `1b24f22`:

- `WhiteboxModel` and `BlackboxModel` (`src/lm_polygraph/utils/model.py`) hide the model behind one
  class. Estimators name their inputs (`stats_dependencies`) and stat calculators produce them.
- `GenerationParametersFactory` (`utils/generation_parameters.py`) merges generation parameters as
  config > model-native > default, and the defaults are explicit (`top_p` 1.0, `repetition_penalty` 1.0).
- `WhiteboxModel.generate` adds a `_ScoresProcessor` to the logits processors and replaces
  `generation.scores` with what it recorded ("original scores").
- `WhiteboxModel.tokenize` applies the chat template and then tokenizes with `add_special_tokens=False`.

One detail matters for us. In transformers 5.7 (`GenerationMixin._get_logits_processor`) custom
logits processors are merged after the built-in ones such as the repetition penalty, and before the
sampling warpers (temperature, top-k, top-p). So LM-Polygraph's "original" scores still include the
repetition penalty. `generate(..., output_logits=True)` returns the logits before any processor, so we
use those for the raw values instead of a logits processor.

We take three ideas (explicit generation parameters, raw scores, `add_special_tokens=False`) but not
the stat-calculator graph: our JSONL cache already plays the role of the stats store.

## Model registry

`configs/registry/models.yaml` holds one entry per model; it sits in a subfolder because config v2 reads
every `configs/*.yaml` as a run config. Keys: family, size label, status (`benchmarked` or
`candidate`), gated flag, licence, default precision, backend, and

- the id the backend needs: `hf_id` for `hf`; `model_id` (and `endpoint`) for `openai_compat`, so a
  model without Hugging Face weights, such as Ollama's `qwen2.5:0.5b`, fits the same format;
- `chat_template_kwargs`, `stop_strings` (extra stop strings of a family, filled from the smoke
  runs; the HF backend cuts the answer and its scored tokens before the first one), `trust_remote_code`;
- `generation`: overrides of the project's generation defaults;
- `signals`: the signals the model provides, when they differ from its backend's default (`hf`: white
  box without hidden states; `openai_compat`: text only, since servers differ in whether they return
  log-probs). `common.models.model_signals(spec)` gives the result, for `cli methods --model`.

`common/models.py` reads it (`get_model`, `model_names`, `hf_ids`, `model_ids`, `model_signals`) and rejects unknown
keys and values, so a typo fails loudly. Family differences live in this file as data, not as code
branches.

`scripts/generate.py` accepts every model of the registry, any backend, benchmarked or candidate
(`MODELS = model_ids()`: `hf_id` or `model_id`), so the new-family and text-only runs need no code
change.
Moving the other lists (`MODEL_ORDER`, `SIZE_LABEL`, the scripts' own `MODELS`) is part of the
pipeline and method work (plan, persons B and E).

## Signals and access levels

A backend declares which signals it provides; a method declares which it needs
(`common/capabilities.py`, person D). The access levels stay as named bundles:

| Access level | Signals |
|---|---|
| text_only | TEXT, SAMPLE_TEXT, CHAT |
| logprobs | + TOKEN_LOGPROBS, TOP_LOGPROBS(k) |
| white_box | + FULL_DISTRIBUTION, PROMPT_SCORING, HIDDEN_STATES (declared, not provided yet) |

## Backend protocol

`common/backends/base.py` (no torch import); `load_backend("qwen0.5b", device=..., precision=...)`
picks the class from the model's `backend` field:

```python
class ModelBackend(Protocol):
    spec: ModelSpec

    def capabilities(self) -> frozenset[Signal]: ...  # Signal from common.capabilities
    def generate(self, prompt: str, params: GenerationParams, *, n: int, do_sample: bool) -> list[Generation]: ...
    def chat(self, messages: list[dict], params: GenerationParams) -> str: ...
    def score_next_token(self, messages: list[dict], candidates: list[str]) -> dict[str, float]: ...
    def hidden_states(self, text: str) -> Any: ...  # raises NotImplementedError for now
```

- `GenerationParams` lists every value explicitly: temperature (0.7), top_p (1.0), top_k (0 = off),
  repetition_penalty (1.0), max_new_tokens (32) and num_samples (10). `generation_params(spec, **run)`
  resolves them as run config > `models.yaml` > project default. They never come from the model's own
  `generation_config` (G2). The seed and the newline stop rule stay in `scripts/generate.py`.
- `Generation` carries the text and, per scored token, the raw log-prob and entropy (from
  `output_logits`) and the processed ones (from `output_scores`) (G1).
- `backends/hf.py` applies the chat template with `chat_template_kwargs`, tokenizes with
  `add_special_tokens=False` (G3), and falls back to the plain prompt with a warning when the tokenizer
  has no chat template (G4).
- `capabilities()` returns `model_signals(spec)` and decides which methods run. A call that needs a
  signal the backend lacks raises `UnsupportedSignalError` (a `NotImplementedError`) naming the signal:
  a text-only backend raises it from `score_next_token` and `hidden_states`, the HF backend from
  `hidden_states`.
- `ignored_params` names the `GenerationParams` fields a backend cannot apply (an API without `top_k`,
  say). The cache meta records them as `ignored_generation_params` next to `generation_params`, so a
  reader sees which values really shaped the samples. The HF backend applies all of them.
- Greedy decoding resets temperature, top-p and top-k to transformers' own defaults (it ignores them
  anyway), so transformers no longer warns about invalid generation flags.
- `score_next_token` is what p(True) needs: the probability of each candidate token after the chat.
  Option token ids are taken in context (`encode(prompt + "A")` minus `encode(prompt)`), which the
  self-evaluation fixes (person B) build on.

## Cache v3

v3 keeps every v2 field, so all methods keep reading old caches. New:

- rows: `greedy_token_logprobs_raw`, `greedy_token_entropies_raw`, `greedy_ll_sum_raw`,
  `greedy_ll_mean_raw`, `samples_ll_sum_raw`, `samples_ll_mean_raw` (`scripts.generate.cache_fields`). The v2 fields keep the processed
  values, so old and new caches mean the same thing for the same field name.
- `.meta.json` settings: `cache_version: 3`, `backend`, `logprob_source` (`raw_and_processed`, or
  `none` for a text-only backend), and `generation_params` with every value used. `precision` is the
  local model's dtype, and null for a server model (`openai_compat`); `run_benchmark` then skips its
  precision check. The model's own sampling defaults stay in
  `environment.model_generation_config` for reference.

A backend without `TOKEN_LOGPROBS` in its signals (`openai_compat`) writes the same row keys with
every log-prob field null (`scripts.generate.LOGPROB_FIELDS`): its `Generation` carries no token
statistics, and the 0.0 an empty list would give reads as a certain answer. Readers test for null;
the method selection keeps log-prob methods away from such a model anyway (`model_signals`).

`common.generation.generate_answers` (used by the API and the semantic demo) now returns the raw
fields too, but keeps the v2 tokenization until those callers move to the backend.

## Adding a backend

`load_backend` and `ignored_params` (`common/backends/__init__.py`) pick the class from the model's
`backend` field, so a new backend is:

1. a file `common/backends/<name>.py` with a class that follows `ModelBackend`: `load(spec)`,
   `capabilities()`, `generate`, `chat`, `score_next_token`, `hidden_states`, and an `ignored_params`
   class attribute. Calls for a signal it lacks raise `UnsupportedSignalError`.
2. one branch each in `load_backend` and `ignored_params`, an entry in `common.models._BACKEND_ID`
   (which key holds the model's id) and in `BACKEND_SIGNALS` (what it provides by default);
3. a `models.yaml` entry with `backend: <name>`.

`scripts/generate.py` then writes its caches without change; without `TOKEN_LOGPROBS` the log-prob
fields are null (Cache v3). `tests/test_generate_backends.py` runs generate.py end to end through the
text-only backend against a fake server.

### Hidden states (extension point)

`HIDDEN_STATES` is declared but not provided: `BACKEND_SIGNALS["hf"]` leaves it out and
`HFBackend.hidden_states` raises `UnsupportedSignalError`, so no method that needs it is selected.
To add it:

- implement `HFBackend.hidden_states(text)`: one forward pass with `output_hidden_states=True` on the
  templated text (same `render_prompt` and `encode` as generation, so positions match the answer
  tokens), returning per layer the states of the answer tokens (or a pooled vector, as the method
  needs);
- remove `- {Signal.HIDDEN_STATES}` from `BACKEND_SIGNALS["hf"]`;
- store nothing in the cache: hidden states are large and method-specific, so a method calls the
  backend (or reads its own result file) instead of a cache field.

A text-only backend keeps raising, as a chat API returns no states.

## Rescoring v2 caches

`scripts/rescore_cache.py` turns a v2 cache into v3 without generating anything: every stored answer
(greedy and samples) is put after its prompt and scored with one forward pass
(`HFBackend.teacher_force`). The v2 fields and labels stay untouched, so results computed from them do
not change.

    uv run python -m scripts.rescore_cache --model qwen0.5b --n 200
    uv run python -m scripts.rescore_cache --model qwen0.5b --n 200 --dataset mmlu

- A text does not always show which tokens generation scored: the answer stops at the first token
  with a newline, and that token can carry text (`".\n"` ends `"Paris."` without scoring the dot).
  The number of scored tokens is known from the cache (greedy: the token list; samples:
  `ll_sum / ll_mean`), so a text whose plain tokenization gives another count is scored up to the
  stop token of `text + "\n"` instead. Answers that match neither are counted in the report.
- The cache must have been sampled with the settings of the model's `models.yaml` entry (see below),
  because the v3 meta records those as `generation_params`. Otherwise the script stops; `--force`
  rescores anyway and records the cache's real settings.
- The meta becomes a v3 meta with `logprob_source: processed_generated_raw_teacher_forced` and a
  `rescored` entry (date, device, versions); the old environment and run times are kept.
- `<cache>.rescore.json` is the diff report: mean and largest |raw - processed| of `greedy_ll_mean`,
  `greedy_ll_sum`, the mean token entropy and `samples_ll_mean`, their Spearman correlation, and the
  token count mismatches.
- `--verify K` (default 5) generates the greedy answer of the first K questions again and compares
  its raw log-probs from generation with teacher forcing of the same text. The largest difference is
  recorded as `logprob_agreement` in `results/validation/<model>.json` (`common.support`). It passes
  when that is at most `TOLERANCES[precision]`: 1e-4 in float32 (observed 1e-5), 1e-2 in float16, whose rounding
  alone moves logits by about that much (qwen7b, float16 on MPS: 2.3e-3), and 1e-1 in bfloat16 (an
  estimate, not measured yet). An answer that re-tokenizes into another token count is counted, not
  failed, but at least half of the answers must be comparable. `--verify-only` reruns just
  this check on a rescored cache and updates the report and the record.

## Reproducing v2 caches

The v2 caches were sampled with each model's own `generation_config`: Qwen 0.5B and 1.5B with
top_p 0.8, top_k 20, repetition_penalty 1.1, Qwen 3B and 7B with penalty 1.05, and SmolLM2-1.7B with
transformers' default top_k 50 (its config sets none). Those values are the models' `generation:`
entries in `models.yaml`, so a run without overrides samples like the stored cache: same file name, no
tag, and `rescore_cache.py` can record the real settings without a mismatch.
`tests/test_models.py` checks every stored `data/*/*.meta.json` against the registry.

    uv run python -m scripts.generate --model qwen0.5b --n 5

reproduces `data/qwen0.5b/triviaqa_5.jsonl` (same answers; log-likelihoods within 3.3e-4 across
macOS and Windows). `tests/test_backends.py` checks the same on a tiny offline model.

New families get the project defaults (top_p 1.0, top_k 0, repetition_penalty 1.0) unless their entry
says otherwise. Comparing a new family with Qwen under the same sampling needs a Qwen run with
overrides, which `cache_tag` keeps apart from the default cache.

## Family quirks

From `scripts/smoke_models.py`: 5 TriviaQA questions per model, a greedy answer and 3 samples each,
CPU, float32 (`results/smoke/<model>.json`, table in `results/smoke/summary.md`; Qwen3 and OLMo-2 on a
16 GB Windows laptop, Gemma, Llama and Phi on a 62 GB Linux CPU node with gated access). A model passes
when every greedy answer has text and every raw and processed value is finite; everything else is
reported as a quirk. Run it again for a model with
`uv run python -m scripts.smoke_models --models <name>`; the summary is rebuilt from all JSON files,
so runs on different machines add up. All five candidates pass, and teacher forcing agrees with
generation within 1.4e-5 on every one except OLMo-2 (see its row).

| Model | Prompt end (chat template) | BOS | Own sampling settings (ignored by the backend) | Notes |
|---|---|---|---|---|
| qwen3-1.7b | `<\|im_start\|>assistant\n<think>\n\n</think>\n\n` | none | temperature 0.6, top_p 0.95, top_k 20 | `enable_thinking: false` works: the template writes an empty think block and no answer contains one. Short answers (2.2 tokens). |
| olmo2-1b | `<\|assistant\|>\n` | `<\|endoftext\|>`, written by the template (also the EOS id) | none | Very short answers (1.8 tokens), sometimes cut by the model's own EOS ("Fort", "John F."); one sample in an earlier run was empty (EOS as first token). Numbers re-tokenize differently: generated `183`+`0`, the text gives `18`+`30` with the same count, so teacher forcing of stored texts is not exact for this tokenizer (new caches take raw values from generation, so they are not affected). |
| llama3.2-1b / 3b | `<\|start_header_id\|>assistant<\|end_header_id\|>\n\n` | `<\|begin_of_text\|>` from the template; without G3 it would be doubled | temperature 0.6, top_p 0.9 | **Today's date in the prompt**: the template writes `Today Date: <date>` into a default system message, so caches depended on the day they were made (same question and answer "Canada.": `ll_mean` -0.218 on 4 Dec, -0.071 on 5 Dec). Fixed with `date_string: 26 Jul 2024` in `chat_template_kwargs` (the template's own fallback). No pad token: EOS is used as pad. Often full sentences, once a leading "- ". |
| gemma3-1b | `<start_of_turn>model\n` | `<bos>` from the template; without G3 it would be doubled | top_p 0.95, top_k 64 | float32 in models.yaml (the TriviaQA-200 cache was made in float32; bfloat16 is very slow on CPUs without bf16, and float16 can overflow). Once "Here's a concise answer:" and the newline stop cut the real answer off. Samples very repetitive. 262k vocabulary: the v3 logits (`output_logits`) need much more memory than for the other families. |
| phi4-mini | `<\|assistant\|>` | none | none | Loads without `trust_remote_code` (a harmless `rope_parameters` warning). About 15 GB in float32: too much for a 16 GB machine, fine on the 24 GB Mac or a CPU node. No pad token: EOS is used as pad. |
| ollama-qwen0.5b | | | | not applicable: `openai_compat`, text only |

Every family stops at the first newline token (about 2,200 vocabulary entries contain one; Gemma 34).
Two need a `models.yaml` override: Qwen3 (`enable_thinking: false`) and Llama 3.2 (`date_string`).
Llama caches made before the fix (4 and 5 Dec) carry the date of their day and should be generated
again for reproducible numbers.

The sampling settings in the models' own `generation_config` are ignored by the backend (G2). The
self-evaluation plugins that still go through the library's `HFTextGenerationSampler` read them
until they move to the backend.
