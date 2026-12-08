# LLM-probly benchmark report

*Generated 2026-12-08 12:12 UTC by `python -m cli report` (1000 bootstrap rounds).*

AUROC: how well the uncertainty separates wrong from right answers (0.5 = random, 1 = perfect).
**vs best** compares every method with the run's best one by a paired bootstrap: *tied* means the 95 % interval of the AUROC difference contains 0, so the data cannot tell the two apart. **cost** is generation passes per question (1 = the greedy answer alone; registry, CONTRACT.md). ★ marks the pick: the cheapest method that is best or tied with the best. *Pick via API* only allows methods that need text or log-probabilities, which an OpenAI-compatible API returns. If the random reference is tied with the best method, no method beats random on that run.

## Runs

| model | dataset | questions | accuracy | precision, device | methods | semantic model | pick | pick via API |
|---|---|---|---|---|---|---|---|---|
| qwen0.5b | triviaqa | 200 | 0.190 | float32, cpu | 19 | deberta-large | likelihood_mean | likelihood_mean |
| qwen1.5b | triviaqa | 200 | 0.375 | float32, cpu | 19 | deberta-large | likelihood_mean | likelihood_mean |
| qwen3b | triviaqa | 200 | 0.485 | float32, mps | 19 | deberta-large | p_true_zeroshot | p_true_zeroshot |
| qwen7b | triviaqa | 200 | 0.590 | float16, mps | 19 | deberta-large | mean_token_entropy | msp |
| ollama-qwen0.5b | triviaqa | 200 | 0.175 | float32, openai_compat | 8 |  | lexical_similarity | lexical_similarity |
| smollm2-1.7b | triviaqa | 200 | 0.360 | float32, mps | 19 | deberta-large | mean_token_entropy | likelihood_mean |
| qwen3-1.7b | triviaqa | 200 | 0.250 | float32, cpu | 17 | deberta-large | msp | msp |
| llama3.2-1b | triviaqa | 200 | 0.335 | float32, cpu | 17 | deberta-large | mean_token_entropy | likelihood_mean |
| gemma3-1b | triviaqa | 200 | 0.270 | float32, cpu | 17 | deberta-large | msp | msp |
| phi4-mini | triviaqa | 200 | 0.480 | float32, cpu | 17 | deberta-large | likelihood_mean | likelihood_mean |
| qwen0.5b | triviaqa | 1000 | 0.207 | float32, cpu | 11 | deberta-large | eig_val_laplacian | eig_val_laplacian |
| qwen1.5b | triviaqa | 1000 | 0.370 | float32, cpu | 11 | deberta-large | mean_token_entropy | likelihood_mean |
| qwen3b | triviaqa | 1000 | 0.445 | float32, mps | 5 |  | mean_token_entropy | none tied with the best |
| qwen0.5b | mmlu | 200 | 0.195 | float32, cpu | 11 | deberta-large | none (no method beats random) | none (no method beats random) |
| qwen1.5b | mmlu | 200 | 0.360 | float32, cpu | 11 | deberta-large | none (no method beats random) | none (no method beats random) |
| qwen3b | mmlu | 200 | 0.635 | float32, cpu | 5 |  | mean_token_entropy | likelihood_mean |
| smollm2-1.7b | mmlu | 200 | 0.450 | float32, cpu | 5 |  | none (no method beats random) | none (no method beats random) |

## Methods x models, triviaqa 200 (AUROC, best per model in bold)

| method | family | access | cost | qwen0.5b | qwen1.5b | qwen3b | qwen7b | ollama-qwen0.5b | smollm2-1.7b | qwen3-1.7b | llama3.2-1b | gemma3-1b | phi4-mini |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| msp | baseline | logprobs | 1 | 0.684 | 0.751 | 0.756 | 0.819 |  | 0.795 | 0.794 | 0.730 | **0.770** | 0.827 |
| likelihood_mean | baseline | logprobs | 1 | **0.794** | 0.799 | 0.780 | 0.814 |  | 0.809 | 0.757 | 0.798 | 0.742 | 0.846 |
| mean_token_entropy | baseline | white_box | 1 | 0.778 | 0.797 | 0.814 | 0.832 |  | **0.816** | 0.763 | **0.807** | 0.746 | 0.845 |
| dummy_random | baseline | text_only | 1 | 0.567 | 0.521 | 0.500 | 0.560 |  | 0.525 | 0.542 | 0.581 | 0.522 | 0.496 |
| lexical_similarity | agreement | text_only | 11 | 0.757 | 0.752 | 0.757 | 0.735 | 0.694 | 0.796 | 0.775 | 0.781 | 0.758 | 0.846 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.751 | 0.779 | 0.765 | 0.729 | 0.758 | 0.783 | 0.765 | 0.759 | 0.740 | 0.848 |
| semantic_entropy | agreement | logprobs | 12 | 0.741 | 0.780 | 0.762 | 0.729 |  | 0.771 | 0.753 | 0.764 | 0.743 | 0.844 |
| num_semantic_sets | agreement | text_only | 12 | 0.759 | 0.775 | 0.765 | 0.732 | 0.753 | 0.779 | 0.775 | 0.754 | 0.731 | 0.843 |
| eig_val_laplacian | agreement | text_only | 12 | 0.758 | 0.784 | 0.752 | 0.740 | 0.753 | 0.776 | 0.779 | 0.747 | 0.760 | 0.854 |
| deg_mat | agreement | text_only | 12 | 0.751 | 0.779 | 0.751 | 0.731 | 0.754 | 0.785 | 0.770 | 0.757 | 0.768 | 0.850 |
| eccentricity | agreement | text_only | 12 | 0.753 | 0.746 | 0.737 | 0.733 | 0.717 | 0.788 | 0.784 | 0.765 | 0.768 | 0.825 |
| largest_cluster_share | agreement | text_only | 12 | 0.738 | 0.777 | 0.758 | 0.728 | **0.759** | 0.766 | 0.753 | 0.760 | 0.742 | 0.847 |
| greedy_cluster_share | agreement | text_only | 12 | 0.758 | 0.770 | 0.761 | 0.718 | 0.754 | 0.763 | 0.758 | 0.759 | 0.735 | 0.852 |
| cocoa_msp | hybrid | logprobs | 12 | 0.722 | 0.755 | 0.735 | 0.733 |  | 0.794 | 0.779 | 0.743 | 0.763 | 0.837 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.734 | **0.833** | 0.786 | 0.752 |  | 0.789 | 0.832 | 0.755 | 0.752 | **0.879** |
| p_true_zeroshot | self_eval | logprobs | 2 | 0.669 | 0.825 | **0.877** | **0.870** |  | 0.606 | **0.845** | 0.555 | 0.671 | 0.841 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.685 | 0.806 | 0.820 | 0.845 |  | 0.633 | 0.799 | 0.550 | 0.555 | 0.877 |
| p_true_empirical | self_eval | text_only | 11 | 0.643 | 0.769 | 0.820 | 0.790 |  | 0.589 |  |  |  |  |
| verbalized_2s | self_eval | text_only | 2 | 0.584 | 0.538 | 0.713 | 0.734 |  | 0.507 |  |  |  |  |

## Support levels, triviaqa 200

Levels: 0 not run, 1 runs, 2 validated, 3 benchmarked (docs/support.md). The first number is the level the checks prove. In brackets: the level the pair reaches once the pending checks (not implemented or not recorded yet) pass; a failed check caps it. Only the first number is claimed.

| method | qwen0.5b | qwen1.5b | qwen3b | qwen7b | ollama-qwen0.5b | smollm2-1.7b | qwen3-1.7b | llama3.2-1b | gemma3-1b | phi4-mini |
|---|---|---|---|---|---|---|---|---|---|---|
| msp | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 0 | 1 (3) | 1 (3) | 1 (3) | 1 (3) |
| likelihood_mean | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 0 | 1 (3) | 1 (3) | 1 (3) | 1 (3) |
| mean_token_entropy | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 0 | 1 (3) | 1 (3) | 1 (3) | 1 (3) |
| dummy_random | 1 (3) | 1 (3) | 1 (3) | 1 (3) | 0 | 0 | 1 (3) | 1 (3) | 1 (3) | 1 (3) |
| lexical_similarity | 1 (3) | 1 (3) | 1 (3) | 1 (3) | 1 (3) | 0 | 1 (3) | 1 (3) | 1 (3) | 1 (3) |
| discrete_semantic_entropy | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| semantic_entropy | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 0 | 1 (3) | 1 (3) | 1 (3) | 1 (3) |
| num_semantic_sets | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| eig_val_laplacian | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| deg_mat | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| eccentricity | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| decomposed_semantic_entropy | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| largest_cluster_share | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| greedy_cluster_share | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| cocoa_msp | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 0 | 1 (3) | 1 (3) | 1 (3) | 1 (3) |
| cocoa_p_true | 1 | 1 (3) | 1 (3) | 1 (3) | 0 | 0 | 1 (3) | 1 | 1 (3) | 1 (3) |
| p_true_zeroshot | 1 | 2 (3) | 1 (3) | 1 (3) | 0 | 0 | 2 (3) | 1 | 2 (3) | 2 (3) |
| p_true_brainstorm | 2 (3) | 2 (3) | 1 (3) | 1 (3) | 0 | 0 | 2 (3) | 2 (3) | 2 (3) | 2 (3) |
| p_true_empirical | 1 | 2 (3) | 2 (3) | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| verbalized_2s | 2 (3) | 2 (3) | 2 (3) | 2 (3) | 0 | 0 | 0 | 0 | 0 | 0 |

Checks not passed yet:

- level 1: meta_v3 (fail): 19 pairs
- level 1: failed_share (fail): 1 pairs
- level 2: logprob_agreement (pending): 25 pairs
- level 2: correctness (pending): 19 pairs
- level 2: coverage (pending): 9 pairs
- level 2: sanity_auroc (pending): 9 pairs
- level 2: sanity_auroc (fail): 4 pairs
- level 2: parse_rate (fail): 3 pairs
- level 3: label_check (pending): 171 pairs

## Semantic model

The semantic methods (semantic entropy, discrete SE, the graph measures) read one matrix per question that a semantic model builds. The benchmark uses deberta-large (column *semantic model* above). `scripts/compare_semantic_models.py` compares it with deberta-base, roberta-large and the embedding backend (mpnet) on the same answers; *SE vs reference* is the paired bootstrap difference of SE AUROC against deberta-large, *ARI* the agreement of the sample clusters with it (1 = same clusters). *Checks* is the outcome of `cli check-semantic` (label mapping and probe pairs for NLI, embedding checks for mpnet). Full tables: `results/semantic_models.md`.

| model | semantic model | SE AUROC | EigVal AUROC | SE vs reference | mean ARI | checks |
|---|---|---|---|---|---|---|
| qwen0.5b | deberta-large | 0.741 | 0.758 | reference | 1.000 | passed |
| qwen0.5b | deberta-base | 0.737 | 0.750 | -0.004 [-0.026, +0.017] | 0.793 | passed |
| qwen0.5b | roberta-large | 0.745 | 0.756 | +0.004 [-0.013, +0.020] | 0.841 | passed |
| qwen0.5b | mpnet @ 0.9 | 0.743 | 0.782 | +0.002 [-0.076, +0.082] | 0.554 | passed |
| qwen0.5b | mpnet @ 0.8 | 0.736 | 0.782 | -0.005 [-0.107, +0.093] | 0.398 | passed |
| qwen1.5b | deberta-large | 0.780 | 0.784 | reference | 1.000 | passed |
| qwen1.5b | deberta-base | 0.785 | 0.782 | +0.004 [-0.019, +0.030] | 0.897 | passed |
| qwen1.5b | roberta-large | 0.772 | 0.777 | -0.008 [-0.026, +0.010] | 0.927 | passed |
| qwen1.5b | mpnet @ 0.9 | 0.748 | 0.759 | -0.032 [-0.073, +0.009] | 0.717 | passed |
| qwen1.5b | mpnet @ 0.8 | 0.750 | 0.760 | -0.030 [-0.077, +0.016] | 0.680 | passed |

## qwen0.5b/triviaqa_200

Accuracy 0.190, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| likelihood_mean ★ | baseline | logprobs | 1 | 0.794 | [0.707, 0.878] | best |  | 0.674 | 0.583 |  | 0.00 |
| mean_token_entropy | baseline | white_box | 1 | 0.778 | [0.689, 0.863] | tied | -0.017 [-0.059, +0.024] | 0.674 | 0.532 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.759 | [0.657, 0.847] | tied | -0.036 [-0.129, +0.064] | 0.676 | 0.530 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.758 | [0.655, 0.845] | tied | -0.036 [-0.128, +0.056] | 0.679 | 0.517 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.758 | [0.649, 0.844] | tied | -0.036 [-0.129, +0.058] | 0.674 | 0.530 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.757 | [0.663, 0.839] | tied | -0.038 [-0.103, +0.031] | 0.692 | 0.467 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.753 | [0.653, 0.839] | tied | -0.041 [-0.128, +0.054] | 0.681 | 0.517 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.751 | [0.650, 0.839] | tied | -0.043 [-0.136, +0.051] | 0.686 | 0.514 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.751 | [0.646, 0.839] | tied | -0.044 [-0.137, +0.054] | 0.680 | 0.520 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.741 | [0.636, 0.831] | tied | -0.053 [-0.149, +0.045] | 0.686 | 0.510 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.738 | [0.636, 0.829] | tied | -0.056 [-0.155, +0.044] | 0.688 | 0.500 |  | 0.00 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.734 | [0.642, 0.816] | tied | -0.060 [-0.159, +0.029] | 0.704 | 0.468 |  | 0.11 |
| cocoa_msp | hybrid | logprobs | 12 | 0.722 | [0.614, 0.819] | tied | -0.073 [-0.162, +0.019] | 0.698 | 0.479 |  | 0.00 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.685 | [0.588, 0.769] | worse | -0.109 [-0.208, -0.013] | 0.730 | 0.291 | 0.662 | 0.29 |
| msp | baseline | logprobs | 1 | 0.684 | [0.579, 0.783] | worse | -0.110 [-0.186, -0.031] | 0.719 | 0.427 |  | 0.00 |
| p_true_zeroshot | self_eval | logprobs | 2 | 0.669 | [0.581, 0.751] | worse | -0.126 [-0.232, -0.028] | 0.744 | 0.275 | 0.690 | 0.11 |
| p_true_empirical | self_eval | text_only | 11 | 0.643 | [0.565, 0.718] | worse | -0.152 [-0.251, -0.055] | 0.753 | 0.152 | 0.696 | 0.89 |
| verbalized_2s | self_eval | text_only | 2 | 0.584 | [0.505, 0.658] | worse | -0.211 [-0.319, -0.105] | 0.777 | 0.090 | 0.722 | 0.22 |
| dummy_random | baseline | text_only | 1 | 0.567 | [0.467, 0.669] | worse | -0.227 [-0.365, -0.085] | 0.771 | 0.160 |  | 0.00 |

## qwen1.5b/triviaqa_200

Accuracy 0.375, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_p_true | hybrid | logprobs | 13 | 0.833 | [0.775, 0.886] | best |  | 0.423 | 0.571 |  | 0.31 |
| p_true_zeroshot | self_eval | logprobs | 2 | 0.825 | [0.764, 0.883] | tied | -0.008 [-0.064, +0.054] | 0.411 | 0.650 | 0.335 | 0.31 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.806 | [0.738, 0.864] | tied | -0.027 [-0.093, +0.036] | 0.427 | 0.577 | 0.389 | 0.50 |
| likelihood_mean ★ | baseline | logprobs | 1 | 0.799 | [0.737, 0.855] | tied | -0.035 [-0.093, +0.022] | 0.427 | 0.642 |  | 0.00 |
| mean_token_entropy | baseline | white_box | 1 | 0.797 | [0.736, 0.850] | tied | -0.037 [-0.098, +0.028] | 0.435 | 0.633 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.784 | [0.717, 0.841] | worse | -0.049 [-0.098, -0.007] | 0.441 | 0.506 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.780 | [0.719, 0.831] | worse | -0.053 [-0.101, -0.005] | 0.451 | 0.510 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.779 | [0.711, 0.835] | worse | -0.054 [-0.103, -0.011] | 0.449 | 0.499 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.779 | [0.716, 0.830] | worse | -0.055 [-0.105, -0.008] | 0.452 | 0.508 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.777 | [0.714, 0.830] | worse | -0.057 [-0.107, -0.008] | 0.452 | 0.507 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.775 | [0.716, 0.830] | worse | -0.058 [-0.109, -0.010] | 0.453 | 0.504 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.770 | [0.705, 0.826] | worse | -0.063 [-0.116, -0.013] | 0.455 | 0.501 |  | 0.00 |
| p_true_empirical | self_eval | text_only | 11 | 0.769 | [0.705, 0.824] | worse | -0.065 [-0.131, -0.000] | 0.468 | 0.467 | 0.303 | 2.31 |
| cocoa_msp | hybrid | logprobs | 12 | 0.755 | [0.682, 0.822] | worse | -0.078 [-0.140, -0.024] | 0.457 | 0.480 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.752 | [0.680, 0.817] | worse | -0.082 [-0.137, -0.033] | 0.460 | 0.479 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.751 | [0.671, 0.821] | worse | -0.082 [-0.156, -0.016] | 0.450 | 0.579 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.746 | [0.672, 0.811] | worse | -0.087 [-0.148, -0.035] | 0.469 | 0.455 |  | 0.00 |
| verbalized_2s | self_eval | text_only | 2 | 0.538 | [0.488, 0.587] | worse | -0.296 [-0.365, -0.226] | 0.606 | 0.081 | 0.563 | 0.61 |
| dummy_random | baseline | text_only | 1 | 0.521 | [0.439, 0.610] | worse | -0.313 [-0.406, -0.214] | 0.597 | 0.131 |  | 0.00 |

## qwen3b/triviaqa_200

Accuracy 0.485, float32, mps.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p_true_zeroshot ★ | self_eval | logprobs | 2 | 0.877 | [0.830, 0.921] | best |  | 0.262 | 0.793 | 0.176 | 0.24 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.820 | [0.764, 0.873] | worse | -0.057 [-0.107, -0.012] | 0.299 | 0.689 | 0.259 | 0.47 |
| p_true_empirical | self_eval | text_only | 11 | 0.820 | [0.764, 0.872] | worse | -0.057 [-0.094, -0.022] | 0.304 | 0.619 | 0.198 | 2.79 |
| mean_token_entropy | baseline | white_box | 1 | 0.814 | [0.752, 0.868] | worse | -0.063 [-0.127, -0.003] | 0.301 | 0.681 |  | 0.00 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.786 | [0.721, 0.848] | worse | -0.091 [-0.150, -0.030] | 0.347 | 0.490 |  | 0.24 |
| likelihood_mean | baseline | logprobs | 1 | 0.780 | [0.716, 0.836] | worse | -0.097 [-0.167, -0.030] | 0.324 | 0.626 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.765 | [0.703, 0.823] | worse | -0.112 [-0.173, -0.052] | 0.353 | 0.467 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.765 | [0.702, 0.821] | worse | -0.112 [-0.175, -0.053] | 0.353 | 0.467 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.762 | [0.699, 0.820] | worse | -0.115 [-0.176, -0.056] | 0.354 | 0.464 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.761 | [0.697, 0.818] | worse | -0.117 [-0.178, -0.056] | 0.354 | 0.464 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.758 | [0.696, 0.817] | worse | -0.119 [-0.183, -0.059] | 0.355 | 0.460 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.757 | [0.692, 0.816] | worse | -0.121 [-0.189, -0.056] | 0.363 | 0.457 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.756 | [0.685, 0.820] | worse | -0.121 [-0.192, -0.050] | 0.342 | 0.580 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.752 | [0.686, 0.815] | worse | -0.125 [-0.192, -0.058] | 0.365 | 0.447 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.751 | [0.683, 0.815] | worse | -0.126 [-0.196, -0.056] | 0.366 | 0.445 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.737 | [0.666, 0.804] | worse | -0.140 [-0.210, -0.071] | 0.373 | 0.433 |  | 0.00 |
| cocoa_msp | hybrid | logprobs | 12 | 0.735 | [0.666, 0.801] | worse | -0.143 [-0.214, -0.070] | 0.372 | 0.430 |  | 0.00 |
| verbalized_2s | self_eval | text_only | 2 | 0.713 | [0.659, 0.766] | worse | -0.164 [-0.223, -0.103] | 0.395 | 0.350 | 0.412 | 0.70 |
| dummy_random | baseline | text_only | 1 | 0.500 | [0.417, 0.584] | worse | -0.378 [-0.473, -0.286] | 0.504 | 0.093 |  | 0.00 |

## qwen7b/triviaqa_200

Accuracy 0.590, float16, mps.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p_true_zeroshot | self_eval | logprobs | 2 | 0.870 | [0.815, 0.920] | best |  | 0.189 | 0.767 | 0.220 | 0.34 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.845 | [0.785, 0.896] | tied | -0.025 [-0.075, +0.019] | 0.196 | 0.693 | 0.255 | 0.68 |
| mean_token_entropy ★ | baseline | white_box | 1 | 0.832 | [0.771, 0.885] | tied | -0.038 [-0.106, +0.024] | 0.207 | 0.719 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.819 | [0.757, 0.871] | tied | -0.051 [-0.120, +0.023] | 0.210 | 0.709 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.814 | [0.749, 0.870] | tied | -0.056 [-0.124, +0.015] | 0.212 | 0.697 |  | 0.00 |
| p_true_empirical | self_eval | text_only | 11 | 0.790 | [0.732, 0.851] | worse | -0.080 [-0.127, -0.036] | 0.240 | 0.531 | 0.193 | 5.85 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.752 | [0.685, 0.816] | worse | -0.118 [-0.190, -0.040] | 0.272 | 0.432 |  | 0.34 |
| eig_val_laplacian | agreement | text_only | 12 | 0.740 | [0.671, 0.807] | worse | -0.131 [-0.210, -0.047] | 0.274 | 0.420 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.735 | [0.668, 0.800] | worse | -0.136 [-0.213, -0.052] | 0.275 | 0.418 |  | 0.00 |
| verbalized_2s | self_eval | text_only | 2 | 0.734 | [0.672, 0.796] | worse | -0.137 [-0.202, -0.070] | 0.279 | 0.409 | 0.320 | 0.91 |
| cocoa_msp | hybrid | logprobs | 12 | 0.733 | [0.664, 0.798] | worse | -0.137 [-0.215, -0.053] | 0.277 | 0.414 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.733 | [0.662, 0.799] | worse | -0.137 [-0.217, -0.052] | 0.278 | 0.405 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.732 | [0.670, 0.793] | worse | -0.139 [-0.211, -0.067] | 0.274 | 0.394 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.731 | [0.663, 0.796] | worse | -0.140 [-0.219, -0.056] | 0.279 | 0.411 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.729 | [0.666, 0.788] | worse | -0.141 [-0.216, -0.070] | 0.274 | 0.392 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.729 | [0.667, 0.789] | worse | -0.141 [-0.215, -0.071] | 0.275 | 0.391 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.728 | [0.664, 0.787] | worse | -0.143 [-0.219, -0.072] | 0.275 | 0.390 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.718 | [0.651, 0.777] | worse | -0.152 [-0.229, -0.078] | 0.279 | 0.374 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.560 | [0.477, 0.637] | worse | -0.311 [-0.414, -0.208] | 0.372 | 0.168 |  | 0.00 |

## ollama-qwen0.5b/triviaqa_200

Accuracy 0.175, float32, openai_compat.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| largest_cluster_share | agreement | text_only | 12 | 0.759 | [0.668, 0.841] | best |  | 0.710 | 0.470 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.758 | [0.668, 0.841] | tied | -0.001 [-0.020, +0.020] | 0.712 | 0.469 |  | 6.01 |
| greedy_cluster_share | agreement | text_only | 12 | 0.754 | [0.661, 0.837] | tied | -0.005 [-0.064, +0.053] | 0.716 | 0.420 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.754 | [0.666, 0.829] | tied | -0.005 [-0.054, +0.040] | 0.714 | 0.458 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.753 | [0.668, 0.825] | tied | -0.005 [-0.058, +0.047] | 0.718 | 0.437 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.753 | [0.664, 0.834] | tied | -0.006 [-0.036, +0.026] | 0.711 | 0.460 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.717 | [0.609, 0.809] | tied | -0.041 [-0.118, +0.021] | 0.722 | 0.444 |  | 0.00 |
| lexical_similarity ★ | agreement | text_only | 11 | 0.694 | [0.583, 0.789] | tied | -0.064 [-0.148, +0.010] | 0.742 | 0.395 |  | 0.00 |

## smollm2-1.7b/triviaqa_200

Accuracy 0.360, float32, mps.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_token_entropy ★ | baseline | white_box | 1 | 0.816 | [0.741, 0.879] | best |  | 0.424 | 0.694 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.809 | [0.738, 0.871] | tied | -0.007 [-0.030, +0.015] | 0.423 | 0.685 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.796 | [0.726, 0.854] | tied | -0.020 [-0.077, +0.047] | 0.445 | 0.585 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.795 | [0.726, 0.855] | tied | -0.021 [-0.085, +0.044] | 0.431 | 0.671 |  | 0.00 |
| cocoa_msp | hybrid | logprobs | 12 | 0.794 | [0.721, 0.853] | tied | -0.023 [-0.088, +0.048] | 0.444 | 0.613 |  | 0.00 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.789 | [0.715, 0.848] | tied | -0.027 [-0.094, +0.042] | 0.443 | 0.600 |  | 0.10 |
| eccentricity | agreement | text_only | 12 | 0.788 | [0.717, 0.848] | tied | -0.029 [-0.095, +0.042] | 0.453 | 0.595 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.785 | [0.714, 0.845] | tied | -0.031 [-0.094, +0.039] | 0.457 | 0.584 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.783 | [0.713, 0.841] | tied | -0.034 [-0.097, +0.038] | 0.459 | 0.550 |  | 0.21 |
| num_semantic_sets | agreement | text_only | 12 | 0.779 | [0.708, 0.835] | tied | -0.037 [-0.105, +0.034] | 0.462 | 0.540 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.776 | [0.701, 0.837] | tied | -0.040 [-0.106, +0.032] | 0.460 | 0.561 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.771 | [0.698, 0.831] | tied | -0.045 [-0.114, +0.027] | 0.459 | 0.539 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.766 | [0.693, 0.827] | tied | -0.051 [-0.118, +0.020] | 0.465 | 0.535 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.763 | [0.688, 0.825] | tied | -0.054 [-0.117, +0.014] | 0.469 | 0.521 |  | 0.00 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.633 | [0.548, 0.708] | worse | -0.183 [-0.276, -0.092] | 0.550 | 0.346 | 0.366 | 0.22 |
| p_true_zeroshot | self_eval | logprobs | 2 | 0.606 | [0.520, 0.687] | worse | -0.210 [-0.294, -0.127] | 0.553 | 0.340 | 0.367 | 0.07 |
| p_true_empirical | self_eval | text_only | 11 | 0.589 | [0.511, 0.666] | worse | -0.227 [-0.331, -0.128] | 0.573 | 0.231 | 0.148 | 1.24 |
| dummy_random | baseline | text_only | 1 | 0.525 | [0.440, 0.612] | worse | -0.292 [-0.406, -0.172] | 0.613 | 0.098 |  | 0.00 |
| verbalized_2s | self_eval | text_only | 2 | 0.507 | [0.473, 0.544] | worse | -0.309 [-0.377, -0.230] | 0.645 | -0.043 | 0.578 | 0.32 |

## qwen3-1.7b/triviaqa_200

Accuracy 0.250, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| p_true_zeroshot | self_eval | logprobs | 2 | 0.845 | [0.780, 0.902] | best |  | 0.555 | 0.618 | 0.725 | 0.50 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.832 | [0.769, 0.895] | tied | -0.013 [-0.065, +0.041] | 0.572 | 0.542 |  | 0.50 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.799 | [0.718, 0.867] | tied | -0.045 [-0.110, +0.018] | 0.577 | 0.616 | 0.741 | 1.15 |
| msp ★ | baseline | logprobs | 1 | 0.794 | [0.730, 0.859] | tied | -0.050 [-0.126, +0.027] | 0.590 | 0.592 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.784 | [0.713, 0.853] | tied | -0.060 [-0.148, +0.028] | 0.595 | 0.480 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.779 | [0.709, 0.845] | tied | -0.066 [-0.153, +0.022] | 0.597 | 0.466 |  | 0.00 |
| cocoa_msp | hybrid | logprobs | 12 | 0.779 | [0.712, 0.848] | tied | -0.066 [-0.150, +0.018] | 0.600 | 0.467 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.775 | [0.706, 0.845] | tied | -0.069 [-0.154, +0.016] | 0.603 | 0.471 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.775 | [0.704, 0.840] | tied | -0.069 [-0.153, +0.017] | 0.605 | 0.447 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.770 | [0.697, 0.842] | tied | -0.074 [-0.163, +0.014] | 0.601 | 0.461 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.765 | [0.692, 0.832] | tied | -0.080 [-0.167, +0.005] | 0.609 | 0.435 |  | 0.01 |
| mean_token_entropy | baseline | white_box | 1 | 0.763 | [0.683, 0.842] | tied | -0.081 [-0.167, +0.005] | 0.594 | 0.566 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.758 | [0.686, 0.828] | tied | -0.086 [-0.175, +0.001] | 0.612 | 0.427 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.757 | [0.676, 0.835] | worse | -0.088 [-0.170, -0.006] | 0.609 | 0.555 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.753 | [0.679, 0.824] | worse | -0.091 [-0.181, -0.003] | 0.614 | 0.423 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.753 | [0.679, 0.823] | worse | -0.092 [-0.184, -0.002] | 0.615 | 0.423 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.542 | [0.436, 0.641] | worse | -0.303 [-0.421, -0.200] | 0.711 | 0.223 |  | 0.00 |

## llama3.2-1b/triviaqa_200

Accuracy 0.335, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_token_entropy ★ | baseline | white_box | 1 | 0.807 | [0.739, 0.870] | best |  | 0.471 | 0.646 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.798 | [0.730, 0.863] | tied | -0.009 [-0.033, +0.012] | 0.474 | 0.631 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.781 | [0.709, 0.852] | tied | -0.026 [-0.080, +0.022] | 0.477 | 0.583 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.765 | [0.689, 0.837] | tied | -0.042 [-0.098, +0.013] | 0.486 | 0.528 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.764 | [0.692, 0.833] | tied | -0.043 [-0.097, +0.010] | 0.491 | 0.557 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.760 | [0.686, 0.831] | tied | -0.047 [-0.106, +0.008] | 0.493 | 0.553 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.759 | [0.685, 0.829] | tied | -0.047 [-0.105, +0.005] | 0.496 | 0.553 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.759 | [0.689, 0.825] | tied | -0.048 [-0.108, +0.006] | 0.495 | 0.553 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.757 | [0.681, 0.831] | tied | -0.049 [-0.105, +0.006] | 0.495 | 0.524 |  | 0.00 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.755 | [0.677, 0.830] | tied | -0.052 [-0.124, +0.015] | 0.487 | 0.536 |  | 0.65 |
| num_semantic_sets | agreement | text_only | 12 | 0.754 | [0.679, 0.824] | worse | -0.053 [-0.112, -0.000] | 0.497 | 0.546 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.747 | [0.671, 0.820] | worse | -0.060 [-0.116, -0.004] | 0.496 | 0.509 |  | 0.00 |
| cocoa_msp | hybrid | logprobs | 12 | 0.743 | [0.665, 0.816] | worse | -0.064 [-0.125, -0.008] | 0.500 | 0.510 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.730 | [0.654, 0.803] | worse | -0.077 [-0.140, -0.017] | 0.511 | 0.550 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.581 | [0.488, 0.669] | worse | -0.225 [-0.339, -0.116] | 0.600 | 0.259 |  | 0.00 |
| p_true_zeroshot | self_eval | logprobs | 2 | 0.555 | [0.472, 0.637] | worse | -0.251 [-0.364, -0.127] | 0.630 | 0.186 | 0.096 | 0.64 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.550 | [0.463, 0.635] | worse | -0.256 [-0.374, -0.138] | 0.621 | 0.161 | 0.097 | 1.62 |

## gemma3-1b/triviaqa_200

Accuracy 0.270, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| msp ★ | baseline | logprobs | 1 | 0.770 | [0.701, 0.842] | best |  | 0.581 | 0.503 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.768 | [0.700, 0.837] | tied | -0.002 [-0.053, +0.041] | 0.584 | 0.459 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.768 | [0.698, 0.832] | tied | -0.003 [-0.052, +0.040] | 0.589 | 0.462 |  | 0.00 |
| cocoa_msp | hybrid | logprobs | 12 | 0.763 | [0.692, 0.831] | tied | -0.007 [-0.038, +0.022] | 0.592 | 0.456 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.760 | [0.686, 0.829] | tied | -0.010 [-0.065, +0.039] | 0.590 | 0.458 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.758 | [0.687, 0.829] | tied | -0.012 [-0.061, +0.033] | 0.586 | 0.430 |  | 0.00 |
| cocoa_p_true | hybrid | logprobs | 13 | 0.752 | [0.669, 0.826] | tied | -0.019 [-0.082, +0.041] | 0.590 | 0.462 |  | 0.75 |
| mean_token_entropy | baseline | white_box | 1 | 0.746 | [0.671, 0.820] | tied | -0.024 [-0.069, +0.018] | 0.596 | 0.467 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.743 | [0.671, 0.809] | tied | -0.027 [-0.081, +0.023] | 0.602 | 0.372 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.742 | [0.668, 0.814] | tied | -0.028 [-0.065, +0.010] | 0.598 | 0.464 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.742 | [0.671, 0.807] | tied | -0.028 [-0.080, +0.024] | 0.603 | 0.368 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.740 | [0.669, 0.805] | tied | -0.030 [-0.085, +0.023] | 0.606 | 0.366 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.735 | [0.661, 0.804] | tied | -0.035 [-0.093, +0.020] | 0.605 | 0.364 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.731 | [0.653, 0.801] | tied | -0.039 [-0.101, +0.018] | 0.607 | 0.357 |  | 0.00 |
| p_true_zeroshot | self_eval | logprobs | 2 | 0.671 | [0.592, 0.753] | worse | -0.099 [-0.188, -0.016] | 0.634 | 0.347 | 0.694 | 0.63 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.555 | [0.468, 0.640] | worse | -0.215 [-0.308, -0.119] | 0.704 | 0.117 | 0.618 | 1.06 |
| dummy_random | baseline | text_only | 1 | 0.522 | [0.433, 0.608] | worse | -0.248 [-0.358, -0.136] | 0.717 | 0.122 |  | 0.00 |

## phi4-mini/triviaqa_200

Accuracy 0.480, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_p_true | hybrid | logprobs | 13 | 0.879 | [0.826, 0.924] | best |  | 0.269 | 0.769 |  | 1.09 |
| p_true_brainstorm | self_eval | logprobs | 12 | 0.877 | [0.828, 0.924] | tied | -0.002 [-0.040, +0.035] | 0.267 | 0.784 | 0.370 | 2.43 |
| eig_val_laplacian | agreement | text_only | 12 | 0.854 | [0.798, 0.904] | tied | -0.025 [-0.066, +0.014] | 0.280 | 0.735 |  | 0.00 |
| greedy_cluster_share | agreement | text_only | 12 | 0.852 | [0.794, 0.903] | tied | -0.027 [-0.073, +0.013] | 0.285 | 0.708 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.850 | [0.794, 0.899] | tied | -0.029 [-0.071, +0.008] | 0.288 | 0.726 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.848 | [0.790, 0.898] | tied | -0.031 [-0.072, +0.009] | 0.288 | 0.700 |  | 0.00 |
| largest_cluster_share | agreement | text_only | 12 | 0.847 | [0.791, 0.896] | tied | -0.032 [-0.073, +0.009] | 0.288 | 0.700 |  | 0.00 |
| likelihood_mean ★ | baseline | logprobs | 1 | 0.846 | [0.791, 0.897] | tied | -0.033 [-0.079, +0.014] | 0.279 | 0.764 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.846 | [0.791, 0.897] | tied | -0.033 [-0.074, +0.007] | 0.286 | 0.725 |  | 0.00 |
| mean_token_entropy | baseline | white_box | 1 | 0.845 | [0.792, 0.898] | tied | -0.034 [-0.086, +0.017] | 0.276 | 0.766 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.844 | [0.788, 0.895] | tied | -0.035 [-0.079, +0.005] | 0.288 | 0.697 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.843 | [0.783, 0.893] | tied | -0.037 [-0.078, +0.008] | 0.291 | 0.691 |  | 0.00 |
| p_true_zeroshot | self_eval | logprobs | 2 | 0.841 | [0.785, 0.895] | worse | -0.038 [-0.074, -0.001] | 0.287 | 0.730 | 0.323 | 1.09 |
| cocoa_msp | hybrid | logprobs | 12 | 0.837 | [0.780, 0.889] | tied | -0.042 [-0.086, +0.001] | 0.290 | 0.713 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.827 | [0.768, 0.883] | tied | -0.053 [-0.106, +0.003] | 0.291 | 0.735 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.825 | [0.765, 0.881] | worse | -0.054 [-0.101, -0.009] | 0.301 | 0.687 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.496 | [0.416, 0.580] | worse | -0.383 [-0.482, -0.291] | 0.512 | 0.094 |  | 0.00 |

## qwen0.5b/triviaqa_1000

Accuracy 0.207, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| eig_val_laplacian ★ | agreement | text_only | 12 | 0.752 | [0.712, 0.794] | best |  | 0.663 | 0.498 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.743 | [0.704, 0.785] | worse | -0.009 [-0.016, -0.001] | 0.668 | 0.478 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.735 | [0.693, 0.778] | worse | -0.017 [-0.028, -0.006] | 0.669 | 0.460 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.732 | [0.688, 0.774] | worse | -0.021 [-0.032, -0.009] | 0.671 | 0.458 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.730 | [0.687, 0.773] | worse | -0.022 [-0.036, -0.009] | 0.671 | 0.456 |  | 1.25 |
| likelihood_mean | baseline | logprobs | 1 | 0.712 | [0.672, 0.747] | worse | -0.040 [-0.085, -0.000] | 0.689 | 0.401 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.710 | [0.667, 0.751] | worse | -0.042 [-0.061, -0.025] | 0.684 | 0.423 |  | 0.00 |
| mean_token_entropy | baseline | white_box | 1 | 0.696 | [0.656, 0.735] | worse | -0.056 [-0.104, -0.012] | 0.698 | 0.372 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.681 | [0.642, 0.717] | worse | -0.072 [-0.112, -0.033] | 0.714 | 0.325 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.639 | [0.595, 0.683] | worse | -0.113 [-0.150, -0.076] | 0.720 | 0.302 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.515 | [0.465, 0.561] | worse | -0.237 [-0.298, -0.174] | 0.780 | 0.065 |  | 0.00 |

## qwen1.5b/triviaqa_1000

Accuracy 0.370, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_token_entropy ★ | baseline | white_box | 1 | 0.799 | [0.770, 0.827] | best |  | 0.436 | 0.632 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.789 | [0.759, 0.818] | tied | -0.010 [-0.020, +0.000] | 0.444 | 0.605 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.777 | [0.746, 0.806] | tied | -0.021 [-0.053, +0.010] | 0.449 | 0.525 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.775 | [0.746, 0.804] | tied | -0.024 [-0.055, +0.007] | 0.451 | 0.520 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.775 | [0.745, 0.803] | tied | -0.024 [-0.053, +0.006] | 0.452 | 0.506 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.773 | [0.743, 0.802] | tied | -0.026 [-0.056, +0.003] | 0.454 | 0.514 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.772 | [0.743, 0.801] | tied | -0.026 [-0.055, +0.002] | 0.453 | 0.503 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.772 | [0.742, 0.801] | tied | -0.027 [-0.057, +0.003] | 0.454 | 0.503 |  | 0.41 |
| eccentricity | agreement | text_only | 12 | 0.753 | [0.721, 0.785] | worse | -0.045 [-0.079, -0.012] | 0.463 | 0.495 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.739 | [0.706, 0.771] | worse | -0.060 [-0.093, -0.028] | 0.465 | 0.547 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.503 | [0.467, 0.540] | worse | -0.296 [-0.343, -0.252] | 0.619 | 0.047 |  | 0.00 |

## qwen3b/triviaqa_1000

Accuracy 0.445, float32, mps.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_token_entropy ★ | baseline | white_box | 1 | 0.816 | [0.790, 0.841] | best |  | 0.342 | 0.668 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.798 | [0.772, 0.824] | worse | -0.018 [-0.027, -0.009] | 0.354 | 0.637 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.769 | [0.740, 0.799] | worse | -0.047 [-0.070, -0.023] | 0.362 | 0.606 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.754 | [0.726, 0.783] | worse | -0.062 [-0.085, -0.038] | 0.397 | 0.452 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.460 | [0.425, 0.495] | worse | -0.356 [-0.400, -0.313] | 0.573 | -0.049 |  | 0.00 |

## qwen0.5b/mmlu_200

Accuracy 0.195, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_token_entropy | baseline | white_box | 1 | 0.580 | [0.471, 0.685] | best |  | 0.759 | 0.203 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.543 | [0.436, 0.648] | tied | -0.037 [-0.088, +0.013] | 0.776 | 0.168 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.533 | [0.450, 0.620] | tied | -0.047 [-0.126, +0.040] | 0.782 | 0.084 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.524 | [0.425, 0.620] | tied | -0.056 [-0.151, +0.036] | 0.786 | 0.073 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.520 | [0.424, 0.620] | tied | -0.060 [-0.155, +0.026] | 0.789 | 0.069 |  | 0.00 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.517 | [0.418, 0.617] | tied | -0.063 [-0.152, +0.023] | 0.792 | 0.073 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.516 | [0.420, 0.611] | tied | -0.064 [-0.224, +0.092] | 0.808 | -0.062 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.507 | [0.403, 0.611] | tied | -0.072 [-0.168, +0.016] | 0.794 | 0.068 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.504 | [0.398, 0.609] | tied | -0.075 [-0.162, +0.011] | 0.796 | 0.062 |  | 0.04 |
| deg_mat | agreement | text_only | 12 | 0.503 | [0.400, 0.608] | tied | -0.077 [-0.173, +0.010] | 0.795 | 0.053 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.501 | [0.394, 0.605] | worse | -0.079 [-0.163, -0.003] | 0.798 | 0.094 |  | 0.00 |

## qwen1.5b/mmlu_200

Accuracy 0.360, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| dummy_random | baseline | text_only | 1 | 0.553 | [0.469, 0.638] | best |  | 0.610 | 0.153 |  | 0.00 |
| eccentricity | agreement | text_only | 12 | 0.534 | [0.464, 0.607] | tied | -0.019 [-0.124, +0.079] | 0.622 | 0.062 |  | 0.00 |
| num_semantic_sets | agreement | text_only | 12 | 0.526 | [0.457, 0.598] | tied | -0.027 [-0.129, +0.074] | 0.628 | 0.052 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.526 | [0.451, 0.602] | tied | -0.027 [-0.133, +0.072] | 0.625 | 0.055 |  | 0.00 |
| eig_val_laplacian | agreement | text_only | 12 | 0.524 | [0.451, 0.596] | tied | -0.029 [-0.133, +0.068] | 0.624 | 0.054 |  | 0.00 |
| deg_mat | agreement | text_only | 12 | 0.524 | [0.449, 0.598] | tied | -0.029 [-0.135, +0.070] | 0.626 | 0.054 |  | 0.00 |
| semantic_entropy | agreement | logprobs | 12 | 0.520 | [0.447, 0.597] | tied | -0.033 [-0.138, +0.066] | 0.631 | 0.047 |  | 0.02 |
| discrete_semantic_entropy | agreement | text_only | 12 | 0.520 | [0.446, 0.597] | tied | -0.033 [-0.139, +0.067] | 0.630 | 0.047 |  | 0.00 |
| mean_token_entropy | baseline | white_box | 1 | 0.508 | [0.421, 0.594] | tied | -0.045 [-0.175, +0.075] | 0.638 | 0.007 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.505 | [0.419, 0.587] | tied | -0.048 [-0.167, +0.071] | 0.646 | 0.006 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.505 | [0.419, 0.587] | tied | -0.048 [-0.167, +0.071] | 0.646 | 0.006 |  | 0.00 |

## qwen3b/mmlu_200

Accuracy 0.635, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| mean_token_entropy ★ | baseline | white_box | 1 | 0.769 | [0.702, 0.834] | best |  | 0.208 | 0.592 |  | 0.00 |
| msp | baseline | logprobs | 1 | 0.768 | [0.700, 0.834] | tied | -0.001 [-0.005, +0.003] | 0.209 | 0.587 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.768 | [0.700, 0.834] | tied | -0.001 [-0.005, +0.003] | 0.209 | 0.587 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.601 | [0.553, 0.650] | worse | -0.168 [-0.233, -0.106] | 0.318 | 0.172 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.551 | [0.468, 0.629] | worse | -0.218 [-0.330, -0.111] | 0.333 | 0.150 |  | 0.00 |

## smollm2-1.7b/mmlu_200

Accuracy 0.450, float32, cpu.

| method | family | access | cost | AUROC | 95 % interval | vs best | Δ AUROC [paired 95 %] | AURC | PRR | ECE | s / question (method) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| msp | baseline | logprobs | 1 | 0.627 | [0.546, 0.702] | best |  | 0.452 | 0.366 |  | 0.00 |
| lexical_similarity | agreement | text_only | 11 | 0.625 | [0.548, 0.701] | tied | -0.002 [-0.064, +0.067] | 0.460 | 0.289 |  | 0.00 |
| likelihood_mean | baseline | logprobs | 1 | 0.583 | [0.510, 0.668] | tied | -0.044 [-0.135, +0.058] | 0.476 | 0.310 |  | 0.00 |
| mean_token_entropy | baseline | white_box | 1 | 0.564 | [0.488, 0.650] | tied | -0.063 [-0.164, +0.050] | 0.498 | 0.221 |  | 0.00 |
| dummy_random | baseline | text_only | 1 | 0.527 | [0.440, 0.605] | tied | -0.100 [-0.214, +0.017] | 0.523 | 0.103 |  | 0.00 |
