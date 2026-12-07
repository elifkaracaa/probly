# Flax/JAX backend (design only)

Status: design, no code. How a JAX model would plug into the experiments (`ModelBackend`,
`docs/model_backends.md`) and into the probly library, how to check that it gives the same numbers as
the PyTorch path, what hardware it needs, and what it would cost.

## Why a native JAX model

Transformers v5 removed its Flax and TensorFlow model classes; PyTorch is its only backend (the
project runs transformers 5.7). A JAX backend therefore cannot be `FlaxAutoModelForCausalLM`. It has to
come from a native JAX implementation of the model. For Gemma there is one: Google DeepMind's `gemma`
package (JAX/Flax, Orbax checkpoints), whose `gm.text.ChatSampler` covers Gemma 2, 3, 3n and 4, and the
Flax NNX Gemma example in the Flax docs. Gemma-3-1B-IT is already a candidate in `models.yaml`, so it is
the natural first model: the PyTorch path exists to compare against.

Only three protocol methods need a JAX version: `generate`, `chat` and `score_next_token`. Every method
that reads the cache (baselines, semantic methods, CoCoA) is already backend-independent, because it
reads the JSONL cache, not the model.

## Placement

### Experiments (`common/backends/jax_gemma.py`)

Follows "Adding a backend" in `docs/model_backends.md`:

- class `JaxGemmaBackend` with `load(spec, device, precision)`, `capabilities()`, `generate`, `chat`,
  `score_next_token`, `hidden_states` (raises `UnsupportedSignalError`, as the HF backend does today);
- `backend: jax` in `models.yaml`, a branch in `load_backend` / `ignored_params`, `_BACKEND_ID["jax"]`
  (the checkpoint, e.g. `ckpt: GEMMA3_1B_IT`) and `BACKEND_SIGNALS["jax"]` = white box without hidden
  states, the same as hf;
- imports of `jax`, `flax` and `gemma` stay inside the module and are loaded lazily by `load_backend`,
  so nothing else in the experiments needs JAX installed.

`scripts/generate.py` then writes v3 caches unchanged: the `Generation` objects carry raw and
processed log-probs like the HF backend's, and the meta records `backend: jax`, the JAX version and
the device.

### Library (`src/probly/representer/sampler/`)

probly keeps one module per framework next to a shared `_common.py` (`torch.py`, `flax.py`,
`sklearn.py`, `huggingface.py`) and registers framework code lazily
(`sampling_preparation_traverser.delayed_register(FLAX_MODULE)` in `__init__.py`), so importing probly
does not import JAX. Two pre-commit rules apply in `src/probly`:

- `BKN001`: definitions that name a backend carry it as a whole-word prefix, so the class is
  `FlaxTextGenerationSampler` (next to `HFTextGenerationSampler`), helpers `flax_...`;
- `BKN002`: a module that imports `jax` or `flax` at runtime must have `jax` or `flax` in its file
  stem, so the code goes into `flax_text_generation.py` (or into `flax.py`), not into `huggingface.py`.

The library class would take the same arguments as `HFTextGenerationSampler` (`num_samples`,
`max_new_tokens`, `temperature`, `top_k`, `top_p`, `apply_chat_template`, `add_special_tokens`,
`log_likelihood_source`) and return the same `TorchTextGeneration`-like representation, with a
JAX/NumPy array type in place of the torch tensor. The experiments backend would then be a thin
wrapper around it, as `HFBackend` is around transformers. The upstream Flax work (open probly PRs
#650 and #601) is the place to align the array type with before writing it.

## The decoding loop

`ChatSampler` returns text; it does not expose the per-step distributions the cache needs. The
backend therefore runs its own loop on the model's forward pass with a KV cache:

1. render the prompt with the Gemma chat template (`<start_of_turn>user ... <end_of_turn>` /
   `<start_of_turn>model`; Gemma has no system role) and tokenize it with the **Hugging Face tokenizer
   of the same model** (`tokenizers`, no torch needed), so both backends see identical token ids;
2. per step: logits of the last position, `log_softmax` gives the raw log-prob and entropy (G1),
   then repetition penalty, temperature, top-k and top-p as in transformers' order (penalty first,
   then the warpers) give the processed distribution; sample from it with a `jax.random` key derived
   from `seed + question id` (greedy: argmax of the raw logits);
3. stop at the first token whose text contains a newline or at EOS, as `common.generation` does; only
   tokens before the stop are scored;
4. `jax.jit` the step function. JIT compiles once per input shape, so prompts are padded to a few
   length buckets and the sample batch size stays fixed (the Flax Gemma example warns about the same
   recompilation).

`score_next_token` is one forward pass over the templated chat, reading the option tokens in context
(`encode(prompt + "A")` minus `encode(prompt)`), exactly as the HF backend does. `chat` is greedy
generation on a multi-turn template.

## Parity test

The backend is only useful if it gives the PyTorch numbers. Same weights, float32, CPU:

- **Weights:** the HF safetensors of `google/gemma-3-1b-it` converted into the `gemma` parameter tree
  (a name mapping plus transposes), or the official Orbax checkpoint after checking it equals the HF
  weights tensor by tensor. Either way the test first asserts equal weights.
- **Token level:** teacher-force the stored greedy answers of 50 TriviaQA questions through both
  backends and compare raw log-probs per token. Pass: max |diff| below 1e-3 (float32 kernels sum in a
  different order; the PyTorch generation vs teacher-forcing check in `rescore_cache.py` reaches 1e-5,
  so a looser bound is expected across frameworks).
- **Greedy text:** identical greedy answers on the same 50 questions; a divergence is reported with
  the first differing position and the two top-2 margins there (a near tie explains it, a large
  margin is a bug).
- **Samples:** not compared one to one (different random number generators); instead the mean
  `samples_ll_mean_raw` over the 50 questions must agree within its bootstrap interval.
- **Signals:** `score_next_token` gives the same p(True) per question (|diff| below 1e-3).

The test runs where both frameworks are installed and is skipped otherwise, like the tiny-model
tests.

## Hardware

- CPU: works and is enough for the parity test on a 1B model.
- Apple GPUs: JAX's Metal plugin (`jax-metal`) is experimental, and recent JAX versions are reported
  to fail on it; third-party Metal plugins are alpha or beta. The 24 GB Mac stays a PyTorch (MPS)
  machine.
- Real runs: a CUDA GPU (school machines) or a TPU (Colab, Kaggle), where JAX is first class.

## Effort estimate

One person, assuming the PyTorch path stays the reference:

| Part | Estimate |
|---|---|
| weight conversion + equality check | 1-2 days |
| decoding loop with raw/processed log-probs, stop rule, JIT buckets | 3-4 days |
| `score_next_token`, `chat`, registry and dispatch | 1 day |
| parity test and its report | 2 days |
| library sampler (`FlaxTextGenerationSampler`) aligned with the upstream Flax work | 2-3 days |

About two weeks in total, most of it in the decoding loop and the parity checks. The estimate grows
for every additional family, because each needs its own JAX implementation and weight mapping;
Gemma is the only one of our families with an official one.

## Open questions

- Is a JAX backend worth it for this project's questions? It adds no new signal: the same model in
  JAX gives the same numbers by construction. Its value is for probly users who work in JAX.
- Array type of the library representation (JAX arrays or NumPy) has to match what the upstream
  Flax PRs settle on.
- Whether hidden states should come with it: a JAX forward pass can return intermediates cheaply,
  which would make `HIDDEN_STATES` easier to provide there than in the HF backend.
