# Selector vs fixed methods (held-out, triviaqa 200, 100 held-out questions per model)

The selector chooses on the calibration part only; every number below is on the held-out part.

| Model | Selector's choice | Cost | Held-out AUROC | Best fixed on this model (oracle) | Selector - oracle [95 % CI] |
|---|---|---|---|---|---|
| qwen0.5b | likelihood_mean | 1 | 0.828 | mean_token_entropy 0.846 | -0.018 [-0.077, +0.045] |
| qwen1.5b | likelihood_mean | 1 | 0.839 | cocoa_p_true 0.855 | -0.015 [-0.089, +0.063] |
| qwen3b | p_true_zeroshot | 2 | 0.851 | p_true_zeroshot 0.851 | +0.000 [+0.000, +0.000] |
| qwen7b | mean_token_entropy | 1 | 0.855 | p_true_zeroshot 0.880 | -0.025 [-0.114, +0.063] |
| smollm2-1.7b | msp | 1 | 0.795 | likelihood_mean 0.842 | -0.047 [-0.151, +0.044] |
| qwen3-1.7b | msp | 1 | 0.771 | p_true_zeroshot 0.856 | -0.085 [-0.198, +0.028] |
| llama3.2-1b | mean_token_entropy | 1 | 0.800 | mean_token_entropy 0.800 | +0.000 [+0.000, +0.000] |
| gemma3-1b | msp | 1 | 0.760 | deg_mat 0.760 | -0.001 [-0.068, +0.070] |
| phi4-mini | mean_token_entropy | 1 | 0.865 | greedy_cluster_share 0.889 | -0.024 [-0.095, +0.056] |

Mean over the models (selector vs always using one method):

| Strategy | Mean held-out AUROC | Mean cost |
|---|---|---|
| **Selector (per model)** | **0.818** | **1.1** |
| always mean_token_entropy | 0.812 | 1 |
| always likelihood_mean | 0.805 | 1 |
| always cocoa_p_true | 0.793 | 13 |
| always eig_val_laplacian | 0.783 | 12 |
| always deg_mat | 0.782 | 12 |
| always lexical_similarity | 0.782 | 11 |
| always num_semantic_sets | 0.776 | 12 |
| always discrete_semantic_entropy | 0.775 | 12 |
| always msp | 0.773 | 1 |
| always eccentricity | 0.773 | 12 |
| always greedy_cluster_share | 0.770 | 12 |
| always semantic_entropy | 0.767 | 12 |
| always cocoa_msp | 0.767 | 12 |
| always largest_cluster_share | 0.766 | 12 |
| always p_true_zeroshot | 0.758 | 2 |
| always p_true_brainstorm | 0.726 | 12 |

## Over 10 random splits (seeds 0-9)

The table above is one split. Which questions land in the calibration half changes the choice per model, so the selector was rerun on every split:

| Model | Chosen method (number of splits) |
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

Mean held-out AUROC over the models, averaged over the splits:

| Strategy | Mean AUROC (sd over splits) | Selector minus strategy: mean [min, max] over splits |
|---|---|---|
| **Selector (per model)** | **0.800** (0.012) | |
| always mean_token_entropy | 0.801 (0.006) | -0.001 [-0.015, +0.010] |
| always likelihood_mean | 0.797 (0.008) | +0.003 [-0.009, +0.013] |
| always cocoa_p_true | 0.791 (0.011) | +0.008 [-0.006, +0.029] |
| always eig_val_laplacian | 0.778 (0.008) | +0.022 [+0.007, +0.035] |
| always lexical_similarity | 0.776 (0.007) | +0.023 [+0.006, +0.040] |
| always deg_mat | 0.775 (0.009) | +0.024 [+0.008, +0.036] |
| always msp | 0.773 (0.009) | +0.027 [+0.004, +0.045] |
| always num_semantic_sets | 0.773 (0.007) | +0.027 [+0.016, +0.042] |
| always discrete_semantic_entropy | 0.772 (0.007) | +0.027 [+0.015, +0.043] |
| always eccentricity | 0.772 (0.008) | +0.028 [+0.011, +0.046] |
| always semantic_entropy | 0.767 (0.008) | +0.032 [+0.016, +0.051] |
| always greedy_cluster_share | 0.767 (0.009) | +0.033 [+0.018, +0.048] |
| always cocoa_msp | 0.766 (0.009) | +0.033 [+0.015, +0.051] |
| always largest_cluster_share | 0.766 (0.008) | +0.034 [+0.019, +0.052] |
| always p_true_zeroshot | 0.759 (0.008) | +0.041 [+0.025, +0.061] |
| always p_true_brainstorm | 0.737 (0.007) | +0.062 [+0.035, +0.092] |
