# Method selector

Which uncertainty method should I use for my model, with my access and my budget? The selector answers this
per model and turns the chosen method's score into a calibrated confidence in [0, 1]. The result is one profile
per model (`profiles/<model>.json`, format in [`CONTRACT.md`](../CONTRACT.md#profile)) that the API and the demo read.

How it decides, per model (`selector/`):
1. Split the questions into a calibration half (100) and a held-out half (100), stratified by correctness.
2. On the calibration half, rank every method by AUROC and PRR with 95 % bootstrap intervals.
3. Keep only the methods the user can run: their required signals (`common/capabilities.py`) must be offered by
   the access level, and their cost must fit the budget (`common/registry.py`). Methods that failed on more than
   5 % of the questions are left out.
4. Compare every method with the best one in a paired bootstrap. The **cost mode** decides among the methods that
   are not significantly worse: `aware` (default) chooses the cheapest, `budget` the same within `--max-cost`,
   `ignore` the best.
5. **Quality guard**: a method can only be chosen if the lower end of its AUROC interval is above 0.5, i.e. it is
   better than random. If no method passes, the model gets no pick (`no method is better than random`).
6. Calibrate the chosen score with probly's Platt or isotonic calibration (chosen by 5-fold CV).
7. **Budget tiers**: steps 3-6 are repeated for every access level and budget (1, 2, 11, 12, 13, unlimited), so
   the API can serve a lower budget or a weaker access level from the profile alone.
8. The profile records the **support level** of the chosen method on that model ([support.md](support.md)).

Optional, `--stack`: all candidates above the guard are combined in a logistic regression on their
quantile-normalized scores (`selector/combine.py`). The stack replaces the single method only if its held-out
AUROC gain has a 95 % interval above 0 and its combined cost (shared samples and NLI counted once,
`common.registry.combined_cost`) fits the budget.

Run it (from `experiments/llm-probly`):

    MODELS=qwen0.5b,qwen1.5b,qwen3b,qwen7b,smollm2-1.7b,qwen3-1.7b,llama3.2-1b,gemma3-1b,phi4-mini,ollama-qwen0.5b

    uv run python -m selector.select --models $MODELS --save   # choose, calibrate, fill the tiers, write profiles/<model>.json
    uv run python -m selector.select --access text_only --max-cost 2 --cost-mode budget
    uv run python -m selector.evaluate --models $MODELS --splits 10 --out results/selector_held_out.md   # selector vs fixed methods
    uv run python -m selector.profile profiles/qwen1.5b.json                            # print a profile
    uv run python -m cli methods --model ollama-qwen0.5b                                # methods a model can run

**Choice per model** (TriviaQA-200, split seed 0, `profiles/`):

| model | chosen | why | calibration | held-out ECE | support |
|---|---|---|---|---|---|
| qwen0.5b | likelihood_mean | tied with the best (eccentricity), 12x cheaper | Platt | 0.066 | 2 |
| qwen1.5b | likelihood_mean | tied with the best (cocoa_p_true), 13x cheaper | Platt | 0.119 | 2 |
| qwen3b | p_true_zeroshot | best; every cheaper method is significantly worse | isotonic | 0.219 → 0.103 | 1 |
| qwen7b | mean_token_entropy | tied with the best (p_true_zeroshot), 2x cheaper | Platt | 0.126 | 2 |
| smollm2-1.7b | msp | best on the calibration half | isotonic | 0.077 | 0 |
| qwen3-1.7b | msp | tied with the best (cocoa_p_true), 13x cheaper | isotonic | 0.144 | 1 |
| llama3.2-1b | mean_token_entropy | best on the calibration half | isotonic | 0.094 | 1 |
| gemma3-1b | msp | best on the calibration half | Platt | 0.099 | 1 |
| phi4-mini | mean_token_entropy | tied with the best (cocoa_p_true), 13x cheaper | isotonic | 0.051 | 1 |
| ollama-qwen0.5b | greedy_cluster_share | best of the text-only methods (Ollama returns no log-probs) | Platt | 0.021 | 2 |

Support is the lowest level over the chosen method's checks (`docs/support.md`); the profiles at level 1 or 2 reach
level 3 once the pending checks are made. smollm2-1.7b stays at level 0 because its cache is still version 2.

**Held-out check** over 10 random splits ([`results/selector_held_out.md`](../results/selector_held_out.md)).
Which questions land in the calibration half changes the choice:

| model | chosen method (number of splits out of 10) |
|---|---|
| qwen0.5b | likelihood_mean (7), mean_token_entropy (3) |
| qwen1.5b | mean_token_entropy (6), likelihood_mean (4) |
| qwen3b | mean_token_entropy (8), p_true_zeroshot (2) |
| qwen7b | mean_token_entropy (8), msp (2) |
| smollm2-1.7b | likelihood_mean (4), mean_token_entropy (3), msp (3) |
| qwen3-1.7b | msp (7), p_true_zeroshot (2), mean_token_entropy (1) |
| llama3.2-1b | mean_token_entropy (8), likelihood_mean (2) |
| gemma3-1b | msp (8), mean_token_entropy (2) |
| phi4-mini | mean_token_entropy (5), msp (3), likelihood_mean (2) |
| ollama-qwen0.5b | lexical_similarity (8), greedy_cluster_share (1), largest_cluster_share (1) |

A fixed method can only be compared on models that can all run it. With the text-only Ollama model in the set, only
text-only methods qualify, so the comparison below uses the nine Hugging Face models
([`results/selector_held_out_hf.md`](../results/selector_held_out_hf.md)):

| strategy | mean AUROC over models (sd over splits) | selector minus strategy, mean [min, max] | cost |
|---|---|---|---|
| **selector (per model)** | **0.800** (0.012) | | mostly 1 |
| always mean_token_entropy | 0.801 (0.006) | −0.001 [−0.015, +0.010] | 1 |
| always likelihood_mean | 0.797 (0.008) | +0.003 [−0.009, +0.013] | 1 |
| always cocoa_p_true | 0.791 (0.011) | +0.008 [−0.006, +0.029] | 13 |
| always eig_val_laplacian | 0.778 (0.008) | +0.022 [+0.007, +0.035] | 12 |
| always msp | 0.773 (0.009) | +0.027 [+0.004, +0.045] | 1 |
| always semantic_entropy | 0.767 (0.008) | +0.032 [+0.016, +0.051] | 12 |
| always p_true_zeroshot | 0.759 (0.008) | +0.041 [+0.025, +0.061] | 2 |

With all ten models (Ollama included) the selector reaches 0.790 (0.012) and is +0.014 to +0.024 above every
text-only method. That gap mostly reflects that nine of the ten models can use log-prob methods, not the selection.

**Stack** (`--stack`, split seed 0, held-out stack minus best single method): qwen0.5b +0.075 [+0.026, +0.133]
(chosen, cost 25); qwen1.5b +0.035 [−0.023, +0.092]; qwen3b +0.019 [−0.014, +0.058]; qwen7b +0.026 [−0.009, +0.067];
smollm2-1.7b +0.039 [−0.010, +0.097]; qwen3-1.7b +0.023 [−0.035, +0.074]; llama3.2-1b −0.038 [−0.109, +0.036];
gemma3-1b +0.004 [−0.050, +0.058]; phi4-mini −0.008 [−0.058, +0.046]. The API cannot compute a stack yet, so the
saved profiles do not use it.

**Takeaways**
1. Over 10 splits on the nine Hugging Face models the selector is on par with the best fixed method (within ±0.015
   AUROC of always using mean_token_entropy) and 0.02–0.03 better than the semantic methods, which cost 12x more.
   The new families (Qwen3, Llama, Gemma, Phi-4) do not change this.
2. With 100 calibration questions most methods are statistically tied, so the cheapest tied method depends on the
   split (qwen1.5b and qwen3b choose mean_token_entropy on most splits, not the seed-0 pick; ollama-qwen0.5b chooses
   lexical_similarity on 8 of 10). More calibration questions (TriviaQA-1000) would let the selector separate them.
3. The quality guard matters for weak access levels: with `text_only` access on qwen0.5b, verbalized confidence
   (AUROC interval [0.488, 0.710]) would otherwise be chosen because it is tied and cheap; on MMLU, qwen0.5b and
   qwen1.5b get no pick at all. On llama3.2-1b, p_true_zeroshot and p_true_brainstorm are not better than random
   (on gemma3-1b p_true_brainstorm), so the guard keeps them out.
4. Calibration makes the score usable as a confidence: zero-shot p(True) on 3B is overconfident (ECE 0.219) and
   calibration halves that (0.103).
5. Failed questions are ranked most uncertain (`common.evaluate.ranking_uncertainty`), as in the summary tables;
   methods that failed on more than 5 % of the questions are excluded (only p_true_empirical on 7B, 13 of 200).
6. Stacking helps only on qwen0.5b (+0.075); on the other eight models the gain is not significant.
