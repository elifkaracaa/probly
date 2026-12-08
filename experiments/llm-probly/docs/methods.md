# Methods

All methods are plugins in `methods/` (see CONTRACT.md). Each one has a family, and each one reads the same cached generations.

Family, model access (`text_only` / `logprobs` / `white_box`) and cost per question (generation passes,
greedy answer included) are kept in one place, `common/registry.py`; `uv run python -m cli methods` prints them.
The selector reads the same registry.

| Method | Family | Needs logits? | Model calls per question |
|---|---|---|---|
| semantic_entropy | agreement | yes (sample log-likelihoods, `samples_ll_mean`) | 0 LLM calls (reads the 10 cached samples) + one shared NLI matrix per question |
| discrete_semantic_entropy | agreement | no (cluster sizes only) | 0 LLM calls + the same shared NLI matrix |
| largest_cluster_share | agreement | no | 1 - share of the 10 samples in their largest meaning cluster; 0 LLM calls + the same shared NLI matrix (feature for the selector's stacked combination) |
| greedy_cluster_share | agreement | no | 1 - share of the 10 samples with the same meaning as the greedy answer; 0 LLM calls + the same shared NLI matrix (feature for the selector's stacked combination) |
| lexical_similarity | agreement | no (text only, Rouge-L between samples) | 0 |
| p_true_zeroshot | self-eval | yes (probability of "True") | 1 extra LLM call |
| p_true_brainstorm | self-eval | yes (probability of the answer option "A" vs "B") | 1 extra LLM call (the 10 cached samples are shown in the prompt) |
| p_true_empirical | self-eval | no (reads True / False from 10 sampled replies) | 10 extra generations |
| verbalized_2s | self-eval | no (the model writes a confidence number, read from the text) | 1 short extra LLM call |
| msp | baseline | yes (cached greedy log-probs) | 0 |
| likelihood_mean | baseline | yes (cached greedy log-likelihood) | 0 |
| mean_token_entropy | baseline | yes (cached token entropies) | 0 |

## How the cost works

Generation happens once per model: 1 greedy answer and 10 samples per question are cached. Every method reads that cache, so the methods with 0 LLM calls only do arithmetic on saved data. The self-evaluation methods need the LLM again at scoring time, because they ask the model to judge its own answer.

The agreement methods (SE and discrete SE) also run an NLI model on the answers to group them by meaning.
This is a small classifier, not the LLM. Since week 3 the NLI work is done once per question and
shared:

- **One matrix:** the NLI model scores every ordered pair of [greedy answer, 10 samples] once
  (`HFSemanticClusterer.pairwise_nli` in probly); SE, discrete SE and later graph methods all read this matrix.
- **Dedup:** identical answers are sent to the NLI model only once (identical = entailment).
- **Batching:** the pairs of 16 questions share model batches, sorted by length; the model runs on the GPU
  (MPS / CUDA) when there is one.

Effect on qwen0.5b TriviaQA (50 questions, Mac, MPS): 110 -> 56 NLI pairs and 0.47 -> 0.20 s per question,
with identical SE / DSE scores. Over all 200 questions dedup skips 46 % (0.5B) and 74 % (1.5B) of the pairs.

**Decision: no answer normalization before dedup.** We measured whether treating answers that differ only in
case, punctuation or whitespace ("Paris" / "paris." ) as identical would help (deberta-large matrices,
TriviaQA-200, pairs equal after normalization set to entailment):

| | qwen0.5b | qwen1.5b |
|---|---|---|
| NLI pairs skipped, exact dedup | 46.1 % | 74.5 % |
| with normalization | 47.1 % | 77.9 % |
| SE / DSE AUROC | unchanged (0.744 / 0.751) | unchanged (0.776 / 0.779) |
| questions whose SE changes | 0 / 200 | 0 / 200 |

The NLI model already calls every such pair the same meaning, so normalization only saves 1-3 % more pairs and
changes no score. It would add a library option, tests and a cache rule, and has risks of its own: removing
punctuation joins numbers ("3.5" / "35"), removing articles joins different things ("The Maine" / "Maine").
So we keep exact dedup (agreed in review).

## Before / after over week 3 (all four models, TriviaQA-200)

NLI pairs per question, time and AUROC of SE / DSE before week 3 (week-2 results, deberta-base) and after
the week-3 NLI changes (deberta-large, Mac, MPS). Week 2 ran SE and DSE separately, each clustering lazily (comparing a new
answer with one answer of each cluster found so far, both directions), and `build_nli_cache` built the full
matrix again for the analyses and graph measures. Pair counts are recomputed from the saved matrices
(the lazy counts of 3B / 7B from the deberta-large decisions, because they had no deberta-base matrix).

| model | NLI pairs / question, week 2: SE + DSE lazy + full matrix | week 3: one deduplicated matrix | reduction | SE + DSE seconds / question, week 2 | NLI seconds / question, week 3 (first run / cached run) | SE AUROC week 2 -> 3 | DSE AUROC week 2 -> 3 |
|---|---|---|---|---|---|---|---|
| qwen0.5b | 94 + 110 = 204 | 59.3 | -71 % | 3.25 | 0.67 / 0 | 0.740 -> 0.744 | 0.746 -> 0.751 |
| qwen1.5b | 64 + 110 = 174 | 28.1 | -84 % | 1.49 | 0.25 / 0 | 0.781 -> 0.776 | 0.783 -> 0.779 |
| qwen3b | 54 + 110 = 164 | 14.0 | -91 % | 0.55 | 0.13 / 0 | 0.759 -> 0.761 | 0.765 -> 0.765 |
| qwen7b | 49 + 110 = 159 | 6.2 | -96 % | 0.40 | 0.06 / 0 | 0.735 -> 0.729 | 0.734 -> 0.729 |

- **NLI pairs at least halved on every model**, and a second run does no NLI work (persistent NLI cache). Bigger models repeat
  their answers more often, so dedup removes more pairs (and the NLI time falls with model size).
- Compared with SE + DSE alone (94 / 64 / 54 / 49 lazy pairs), the shared matrix is cheaper from 1.5B on, but
  not on 0.5B (59 vs 94): its 0.5B answers are mostly different. The matrix pays off because SE, DSE, the graph
  measures and the hybrid scores all read it, and it is computed once and cached.
- The time comparison is not only the NLI changes: week 3 uses deberta-large (about 3x slower than deberta-base)
  on the GPU (batching), week 2 ran deberta-base as it was then.
- **AUROC changes are within noise** on all models (at most 0.006; the 95 % intervals are about ±0.06; the
  paired bootstrap for 0.5B and 1.5B is in the NLI setup table below; 0.5B DSE also gains from the tie fix).

## NLI setup

Which NLI model, and should the question go in front of each answer? Compared on qwen0.5b and qwen1.5b
TriviaQA-200 with `scripts/compare_nli_setups.py` (full table: `results/nli_setups.md`), against 80 answer
pairs labelled by hand (`data/nli_hand_labels.jsonl`, made with `scripts/label_nli_pairs.py`: 60 stratified by
how the NLI models decide + 20 near duplicates). The
agreement with the labels is weighted to the real mix of answer pairs (the labels over-sample the hard pairs).

| setup | agreement with hand labels | SE AUROC 0.5B / 1.5B | s per question 0.5B / 1.5B |
|---|---|---|---|
| deberta-base | 0.937 | 0.740 / 0.781 | 0.22 / 0.07 |
| deberta-base + question | 0.959 | 0.754 / 0.772 | 0.46 / 0.19 |
| **deberta-large** (default) | **0.971** | 0.744 / 0.776 | 0.71 / 0.23 |
| deberta-large + question | 0.938 | 0.772 / 0.781 | 1.38 / 0.55 |

- No setup changes SE AUROC beyond noise (paired bootstrap against deberta-base: every interval contains 0).
- **Default: deberta-large, answers only.** Its clusters agree best with the human labels (deberta-base merges
  answers people call different), AUROC is the same, and the extra time (about 3x) is paid once per cache.
  It is also LM-Polygraph's default. probly's library default stays deberta-base.
- The question in front of each answer doubles the time and gives no consistent gain.
- probly's rule (no contradiction either way, not neutral both ways) agrees better with the labels than the
  strict rule (entailment both ways) in every setup (0.94-0.97 vs 0.87-0.91): the strict rule splits answers
  like "Annie Hall" and "Annie Hall by John Williams".
- **The labels are reliable:** a second person (Eylül) labelled 20 of the pairs without seeing the first labels
  or the NLI decisions (`data/nli_hand_labels_eylul.jsonl`, `label_nli_pairs --second-labeller 20`): she agreed
  on 20/20 (Cohen's kappa 1.00; 14 of them were not near duplicates). The sample is small, so this shows the
  labelling guideline is clear, not that the labels are perfect.
- Change the setup with `nli_model` / `nli_use_question` in a config (see `docs/pipeline.md`).

## Persistent NLI cache

The NLI matrices are kept on disk, one file per data cache and NLI setup:
`data/<model>/<dataset>_<n>.nli.<tag>.npz` (e.g. `triviaqa_200.nli.deberta-large.npz`; deberta-base on
answers only keeps the week-2 name `.nli.npz`). The runner reads it before SE / DSE and writes new matrices
back, so **a second run on the same data does no NLI work** (`nli_pairs_per_question` is 0 in the record).

Measured on qwen0.5b TriviaQA-200 (deberta-large, Mac, MPS), two runs of
`run_benchmark --methods semantic_entropy,discrete_semantic_entropy --force`:

| run | questions cached | NLI pairs per question | SE seconds per question |
|---|---|---|---|
| 1st (old cache file without fingerprints) | 0/200 | 59.3 | 0.67 |
| 2nd | 200/200 | 0 | 0.00 (0.1 s for all 200, NLI model not loaded) |

Discrete SE shows 0 pairs in both runs because it reads the matrices SE has just made.

`seconds_per_question` in a record is the time of that run, so it is about 0 when the matrices come from
the cache (as CONTRACT.md asks). The cost of the NLI step is kept in `nli_seconds_per_question`: what
building the matrices took (0.67 s per question above), measured in this run or stored in the cache file.
The registry cost of SE / DSE (12) already counts the NLI pass, so the report's picks are not affected.

A cached matrix is only reused when nothing it depends on has changed:

| changes | what happens |
|---|---|
| generator model or dataset (or n) | another data cache, so another file |
| NLI model or question conditioning | another file name; a file whose stored setup does not match is not used |
| the answers of a question (data regenerated) | that question's fingerprint changes, only it is computed again |
| old cache file without fingerprints | everything is computed again and the file is rewritten |

The fingerprint (`common.nli_matrix.matrix_fingerprint`) is a hash of the NLI model name, the question (only
when it is put in front of the answers) and the exact answer texts. Other code that needs the matrices
(e.g. graph measures, hybrid scores) should find the file with `nli_cache_path(data_file, nli_settings())`
and read it with `load_nli_cache`, instead of writing the file name by hand.

## Verbalized confidence prompt

The week-1 prompt ("a number between 0 and 100") makes the models give almost always the same
number: 1.5B says "95" for 170 of 200 questions, 3B says "100" for 145. `scripts/c4_verbalized_prompt.py`
asks the same question with two 0-10 prompts (`common/verbalized.py`): `plain10` (`ASK[10]`, only the
scale changes) and `anchored` (`ASK_ANCHORED`, 0 = certainly wrong, 10 = certainly correct).
Results in `results/<model>/triviaqa_200/c4/`; TriviaQA-200, AUROC, paired bootstrap against the
week-1 prompt on the same questions (1000 resamples). The table is reproduced from the saved files,
without a model, by `uv run python -m scripts.c4_verbalized_prompt --run qwen1.5b --from-saved`
(and `--run qwen3b`, `--run qwen7b`):

| model | 0-100 (week 1) | plain 0-10 | anchored 0-10 | anchored - week 1 | anchored - plain 0-10 |
|---|---|---|---|---|---|
| 1.5B (cpu, float32) | 0.538 | 0.600 | **0.644** | +0.107 [+0.040, +0.174] | +0.044 [-0.032, +0.117] |
| 3B (mps, float16) | 0.713 | 0.793 | **0.804** | +0.091 [+0.045, +0.139] | +0.011 [-0.030, +0.053] |
| 7B (mps, float16) | **0.734** | 0.654 | 0.667 | -0.066 [-0.116, -0.021] | +0.013 [-0.011, +0.039] |

- 3B ran on MPS in float16 (12 GB in float32 does not fit next to the system on a 16 GB Mac). The
  week-1 prompt rerun in that setup (`plain100`) gives exactly the saved scores (same 200 values), so the
  comparison is fair.
- Most of the gain comes from the smaller scale; the anchoring adds a little more, but that part is
  inside the noise on both models.
- **Decision.** Our rule was: if AUROC stays below 0.65 on 1.5B *and* 3B, verbalized becomes a
  baseline only. With the anchored prompt 1.5B is just below (0.644) and 3B is clearly above (0.804),
  so verbalized stays a method, and the anchored prompt is the better prompt on both models. It is
  still far below zero-shot p(True) (0.825 / 0.877), which needs the same one extra model call.
- **7B (30 Nov, 24 GB machine).** On 7B both 0-10 prompts are worse than the week-1 prompt (anchored
  -0.066, interval below 0). So the anchored prompt is not better at every size, and the main table
  keeps the week-1 prompt.
- `verbalized_2s` in the main table uses the week-1 prompt on all sizes; with the 7B result there is no
  reason to switch it.
  0.5B is not part of the rule; its earlier anchored number (0.531) was made before the 0-10 parsing fix.
## Hybrid scores (CoCoA)

CoCoA (Vashurin et al. 2025, https://arxiv.org/abs/2502.04964) multiplies a confidence signal of the
greedy answer with how much the samples disagree with it:
`uncertainty = u(greedy) * (1 - mean similarity(greedy, sample_i))`. Code: `common/hybrid.py`.

- `cocoa_msp`: `u = -log P(greedy)` (the `msp` score); cache only, no model call.
- `cocoa_p_true`: `u = 1 - p(True)` (the `p_true_zeroshot` score); the plugin runs p(True),
  `scripts/hybrid_from_results.py` builds the same record from a saved `p_true_zeroshot.json`.
- Similarity = mean entailment probability greedy -> sample and sample -> greedy, read from the shared
  NLI matrix (deberta-large, persistent NLI cache), so neither method adds an NLI pass. The paper uses a
  cross-encoder similarity instead.

AUROC on TriviaQA-200 (`results/<model>/triviaqa_200/`), compared with the two ingredients
("inconsistency" = `1 - mean similarity` alone, computed with `common.hybrid.inconsistency`):

| method | 0.5B | 1.5B | 3B | 7B |
|---|---|---|---|---|
| msp | 0.684 | 0.751 | 0.756 | 0.819 |
| p_true_zeroshot | 0.669 | 0.825 | **0.877** | **0.870** |
| inconsistency alone | 0.736 | 0.766 | 0.738 | 0.724 |
| cocoa_msp | 0.722 | 0.755 | 0.735 | 0.733 |
| cocoa_p_true | 0.734 | **0.833** | 0.786 | 0.752 |

- The hybrid beats both ingredients only on 1.5B (`cocoa_p_true` 0.833 vs 0.825, inside the
  intervals of about ±0.06). On 0.5B it helps the weak p(True) (+0.065) but does not beat consistency.
- From 3B on it is clearly worse than p(True) alone (-0.09 on 3B, -0.12 on 7B; the paired
  intervals in `summary.md` exclude 0). Reason: the product is about 0 (score < 0.01) for
  54 / 46 / 57 / 79 % of the questions (0.5B / 1.5B / 3B / 7B), and then the ranking among those
  questions is lost. A factor near 0 has two causes: all samples repeat the greedy answer
  (inconsistency < 0.01: 6 / 18 / 38 / 60 % of the questions) or p(True) is about 1
  (1 - p(True) < 0.01: 44 / 25 / 42 / 68 %); some questions have both. On 0.5B it is almost only
  the confident p(True); on 3B and 7B both causes are about equally common and often come
  together: bigger models repeat their answers also when they are wrong (README finding 3) and
  are then also sure of them. (Thanks to Eylül's reviews of #82.)
- Decision: both stay in the table as the `hybrid` family; the selector should not prefer them
  over p(True) from 3B on. A weighted sum or the logistic stack (`selector/combine.py`) avoids the zero product.

## Self-evaluation methods: formula, edge cases, failure rule

The five methods that ask the model about its own answer. All of them score the cached greedy answer
`a` of question `q`; a failed row gets uncertainty 1.0 and `failed: true` (CONTRACT.md rule 3), so it
counts as maximally uncertain and is visible in the level-1 check (share of failed rows). The prompt
text and the reply parsing exist once (`probly.representer.self_evaluation.text`,
`common/self_eval.py`) and are shared by every path.

The p(True) prompt (`build_self_evaluation_text`, Kadavath et al. 2022):

```
Question: <q>
[Here are some ideas that were brainstormed: <s_1>, ..., <s_10>]   (brainstorm only)
Possible answer: <a>
Is the possible answer:
 (A) True
 (B) False
The possible answer is: (
```

### p_true_zeroshot

- **Formula.** One forward pass on the prompt; with `P(A)`, `P(B)` the next-token probabilities of
  the option tokens, `p(True) = P(A) / (P(A) + P(B))` and `uncertainty = 1 - p(True)`. The record
  also stores `coverage = P(A) + P(B)`.
- **Option tokens.** "A" and "B" are read in context, after `" ("` (`_option_token_ids`); a single
  token on all six tokenizer families (id table in #147).
- **Edge cases and failure rule.**
  - Coverage below `MIN_COVERAGE = 0.5`: most of the mass is on other tokens, so `p(True)` is not
    trusted; `p_true = nan` and the row fails.
  - The model is needed (`needs_model`); without it the plugin raises instead of scoring.
- **Level-2 check.** Mean coverage >= 0.9 and sanity AUROC > 0.8.
- **Tests.** `test_huggingface.py::test_p_true_matches_manual_computation`,
  `::test_option_ids_are_read_in_context`, `::test_min_coverage_marks_low_coverage_answers_as_nan`,
  `::test_batch_size_does_not_change_scores`; `test_p_true_plugins.py::test_zeroshot_uncertainty_is_one_minus_p_true`,
  `::test_zeroshot_nan_probability_is_failed_with_uncertainty_one`, `::test_plugins_need_the_model`.

### p_true_brainstorm

- **Formula.** As zero-shot, with the 10 cached samples of the question in the prompt.
- **Edge cases and failure rule.**
  - A row without samples fails and is not evaluated: the prompt would silently become zero-shot.
  - Coverage below 0.5: as zero-shot.
- **Level-2 check.** As zero-shot.
- **Tests.** `test_huggingface.py::test_prompt_text_without_and_with_brainstorm`;
  `test_p_true_plugins.py::test_brainstorm_passes_the_cached_samples_to_the_prompt`,
  `::test_brainstorm_rows_without_samples_are_failed_and_not_evaluated`, `::test_brainstorm_nan_probability_is_failed`.

### cocoa_p_true

- **Formula.** `uncertainty = (1 - p(True)) * (1 - mean similarity(a, s_i))`, with `p(True)` from
  `p_true_zeroshot` and the similarity read from the shared NLI matrix (section "Hybrid scores").
- **Edge cases and failure rule.** A row fails when its `p_true_zeroshot` row failed (the record
  marks which ingredient failed); a matrix without samples is rejected.
- **Level-2 check.** Coverage and sanity AUROC as zero-shot; the sanity check is the zero-shot one,
  because the p(True) call is the same (`scripts/sanity_self_eval.py` records it as
  `sanity_auroc:cocoa_p_true`).
- **Tests.** `test_hybrid.py::test_cocoa_multiplies_confidence_and_inconsistency`,
  `::test_record_marks_failed_ingredient_and_checks_ids`, `::test_matrix_without_samples_is_rejected`,
  `::test_cocoa_p_true_plugin_uses_the_p_true_record`.

### p_true_empirical

- **Formula.** The same prompt is sampled 10 times (temperature 1.0, 3 new tokens, the other settings
  from models.yaml). Each reply is read by `parse_judgment`: it is True if, after leading markdown,
  quotes and brackets, it starts with "true" or the option "A", False for "false" or "B", otherwise
  unreadable. `p(True) = #True / #readable`, `uncertainty = 1 - p(True)`; `parsed_fraction =
  #readable / 10` is stored per question.
- **Edge cases and failure rule.**
  - Unreadable replies are left out, not counted as False: "4 True, 1 False, 5 unreadable" gives 0.8,
    not 0.4.
  - No readable reply: the row fails.
  - Question `i` is sampled with seed `42 + i`, so a score does not depend on the other questions or
    on the batch size. The seed is recorded only for a local model; a text-only backend does not
    see torch's seed.
- **Level-2 check.** Parse rate (mean `parsed_fraction`) >= 0.95.
- **Tests.** `test_huggingface.py::test_parse_judgment`; `test_self_eval_rules.py::test_empirical_p_true`,
  `::test_no_readable_reply_is_failed_with_uncertainty_one`, `::test_sampled_judgments_samples_the_true_false_prompt`;
  `test_verbalized_plugins.py::test_empirical_p_true_is_the_share_of_true_judgments`,
  `::test_empirical_unreadable_replies_are_not_counted_as_false`,
  `::test_empirical_no_readable_reply_is_failed_with_uncertainty_one`,
  `::test_empirical_samples_every_question_with_its_own_seed`, `::test_empirical_stores_where_a_local_model_ran`.

### verbalized_2s

- **Formula.** A chat of the question (user), the greedy answer (assistant) and "How confident are
  you that your answer is correct? Reply with only a number between 0 and 100." (user).
  The reply (greedy, at most 8 new tokens) is read by `parse_confidence`;
  `uncertainty = 1 - confidence`.
- **Edge cases of `parse_confidence`.**
  - A stated fraction ("8 out of 10", "8/10") or percentage ("85%", "90 percent") is read as written,
    whatever scale was asked; a fraction with denominator 0 is ignored.
  - Otherwise the first number is read on the asked scale and clipped to it ("250" on 0-100 gives 1.0).
  - On the 0-100 scale a decimal of at most 1 ("0.99") is already a fraction; on 0-10 "1.0" means 1/10.
- **Failure rule.** No number in the reply: the row fails (confidence 0, uncertainty 1.0).
- **Level-2 check.** Parse rate (1 - share of failed rows) >= 0.95.
- **Tests.** `test_verbalized.py::test_parse_confidence` (one case per rule above);
  `test_self_eval_rules.py::test_verbalized_confidence_asks_in_a_chat_and_reads_the_reply`,
  `::test_verbalized_confidence_without_a_number_is_failed`;
  `test_verbalized_plugins.py::test_verbalized_2s_unreadable_reply_is_failed_with_confidence_zero`,
  `::test_verbalized_plugin_uncertainty_is_one_minus_confidence`.

### How the two sampled methods reach the model

`verbalized_2s` and `p_true_empirical` call the model only through `ModelBackend.chat` and
`ModelBackend.generate` (`common/self_eval.py`), so they also run on a text-only API backend. Their
settings are the model's models.yaml entry with the method's own values on top, never a run's
generation overrides (decisions.md, 7 Dec). The record stores them as `call_settings`, with the
parameters the backend ignores. The three log-prob p(True) methods need the next-token
distribution and run only on a local model.

### Level-2 checks per family (7 Dec)

Checks of `common/support.py` (plan section 4.5): p(True) methods need coverage >= 0.9 and sanity
AUROC > 0.8, the two sampled methods a parse rate >= 0.95. Sanity: `scripts/sanity_self_eval.py`
(10 questions, right and wrong answer, `results/sanity/`); parse rate of the new families on the first
20 TriviaQA-200 questions: `scripts/self_eval_check.py` (`results/<model>/triviaqa_200/analysis/
self_eval_check.json`, with every reply); Qwen2.5 parse rate and coverage from the 200-question
records. Cells: pass/fail, then the values.

| method | check | Qwen2.5-0.5B | Qwen2.5-1.5B | Qwen3-1.7B | Llama-3.2-1B | Gemma-3-1B | Phi-4-mini |
|---|---|---|---|---|---|---|---|
| p_true_zeroshot | coverage / sanity | **fail** 1.00 / 0.75 | pass 1.00 / 0.99 | pass 1.00 / 0.97 | **fail** 1.00 / 0.79 | pass 0.99 / 0.85 | pass 1.00 / 0.98 |
| p_true_brainstorm | coverage / sanity | pass 1.00 / 1.00 | pass 1.00 / 1.00 | pass 1.00 / 1.00 | pass 0.99 / 0.88 | pass 0.98 / 0.99 | pass 1.00 / 1.00 |
| cocoa_p_true | as zero-shot (same p(True) call) | **fail** | pass | pass | **fail** | pass | pass |
| p_true_empirical | parse rate | **fail** 0.93 | pass 1.00 | **fail** 0.43 | **fail** 0.03 | pass 0.995 | pass 0.995 |
| verbalized_2s | parse rate | pass 1.00 | pass 1.00 | pass 1.00 | pass 1.00 | pass 1.00 | pass 1.00 |

Qwen2.5-3B/7B (rerun by Sude, 200 questions; 3B float32, 7B float16 on MPS): `p_true_empirical` parse rate
pass 0.998 / **fail** 0.831, `verbalized_2s` pass 1.00 / 1.00. The sanity of the log-prob p(True) is not run on
3B/7B (they do not fit next to the system on a 16 GB Mac). Phi-4-mini was checked by Alexandru (CIP, CPU,
float32), with the same scripts.

Cause of each failure:

- **Zero-shot p(True) on Qwen2.5-0.5B (sanity 0.75) and Llama-3.2-1B (0.79).** The model's
  judgment, not the prompt or the tokens: coverage is 1.00 on both, so the model answers with the
  options, and the week-1 code gave the same 0.755 on 0.5B. With its own samples in the prompt
  (brainstorm) both pass. On the full TriviaQA-200, Llama's zero-shot AUROC is 0.555 (#161).
- **Empirical p(True) on Qwen3 (0.43) and Llama (0.03).** The reply format: within the 3 new
  tokens the models restate the prompt ("The possible answer" 63 / 69 of 200 replies, "The correct
  answer" 25 / 41, Llama also "To determine the", "Let's analyze") and never reach an option.
  Readable replies are read correctly ("(B) False", "**(B)", "(False)"). Gemma answers "(A)" / "(B)"
  directly and passes; so does Qwen2.5-1.5B. Qwen2.5-7B shows the same pattern (0.831: "The possible
  answer" 261 of 2000 replies, "To determine if" 30, 13 questions without a readable reply, as with the
  old code), while 3B answers with the option (0.998).
- **Empirical p(True) on Qwen2.5-0.5B (0.93).** About 7 % of its replies are neither an option nor
  True/False; the 200-question score is also seed-sensitive (known limitations).
- **verbalized_2s** passes the parse check everywhere, but its sanity AUROC is about 0.5 on every
  family (0.495 / 0.550 / 0.490 / 0.600 / 0.500 / 0.440): the models give almost the same number to right and
  wrong answers (Qwen2.5 "95", Llama "50" in 16 of 20 replies, Gemma "100", Phi "95" in 17 of 20).

### p(True) prompt mode per family

The log-prob p(True) methods have two prompt modes: `plain_ab` (the plain text ending with " (",
the plugins' mode, decisions.md 9 Nov) and `chat_groups` (the same text inside the model's chat
template, options "True" / "A" / "(A" and their False counterparts). Zero-shot coverage / sanity:

| family | plain_ab | chat_groups | chosen |
|---|---|---|---|
| Qwen2.5-1.5B | 1.00 / 0.99 | 0.96 / 0.99 (week 1) | plain_ab |
| Qwen3-1.7B | 1.00 / 0.97 | 0.00 / 0.50 | plain_ab |
| Llama-3.2-1B | 1.00 / 0.79 | 0.01 / 0.50 | plain_ab |
| Gemma-3-1B | 0.99 / 0.85 | 0.00 / 0.50 | plain_ab |
| Phi-4-mini | 1.00 / 0.98 | 1.00 / 1.00 | plain_ab |

In `chat_groups` almost no mass is on the option tokens on the new families: the reply starts with
something else. Llama and Qwen3 restate the prompt (as in their empirical replies), Qwen3 also gets
its thinking template (`HFSelfEvaluator` applies the chat template without the model's
`chat_template_kwargs`), and Gemma most likely starts with "(" alone (its empirical replies are
"(A)"; "(A" is not one token there). `plain_ab` puts the " (" into the prompt, so the next token is
the option. Brainstorm gives the same picture (`results/sanity/p_true_chat_groups_brainstorm_*`).
Phi-4-mini is the one family where `chat_groups` works too: it answers with the option inside its chat
template. Both modes pass there, so `plain_ab` stays for every family and the families keep one prompt.

## Known limitations

- The hand labels come from one person (60 pairs); a second person labels a subset to measure how much
  people agree (`label_nli_pairs --second-labeller`).
- The results in `results/<model>/triviaqa_200/` were made with deberta-base; they are rerun with the new default
  on day 4.
- SE differs from discrete SE only in the likelihood weights, so the two give almost the same AUROC (0.740 vs 0.744 at 0.5B, 0.781 vs 0.783 at 1.5B).
- Perplexity is not a separate method: perplexity = exp(−likelihood_mean), and exp keeps the order, so it gives
  exactly the same ranking (AUROC, AURC and PRR are identical; checked on 0.5B, 1.5B, 3B and 7B). It was removed
  in week 3 so the selector does not get the same method twice.
- **p_true_empirical depends on the seed** with 10 samples per question when the model's judgments are
  mixed: on Qwen2.5-0.5B the AUROC over 5 seed bases is 0.604 ± 0.035 (0.563-0.643; the main table's
  seed 42 gives 0.643), on Qwen2.5-1.5B, whose judgments are consistent, 0.763 ± 0.005 (0.756-0.769);
  `results/qwen{0.5b,1.5b}/triviaqa_200/analysis/p_true_empirical_seeds.json`
  (`scripts/empirical_seed_spread.py`). Report it as mean ± sd, not one run.
- **p_true_empirical allows 3 new tokens**, so families that restate the prompt before the option
  (Qwen3, Llama) fail the parse check. A longer reply with a parser that looks for the option inside it
  would fix this, but changes the method for every family (all results rerun): a follow-up.
- **verbalized_2s on 0-100**: a reply "10" is read as 10 %, although Gemma sometimes seems to mean 10 out
  of 10 (4 of its 20 replies). The rule is applied as asked; the reply is ambiguous.
- **chat_groups ignores `chat_template_kwargs`** (`HFSelfEvaluator`), so Qwen3 gets its thinking template
  there; the plugins use `plain_ab`, which has no template.
