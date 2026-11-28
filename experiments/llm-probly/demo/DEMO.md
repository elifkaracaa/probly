# LLM-probly demo: which uncertainty method for which model

Question -> answer -> chosen method -> calibrated confidence. Generated from the selector profiles.

## Overview

| Model | Chosen method | AUROC [95 % CI] | Best single method | Calibration | ECE | Relative cost |
|---|---|---|---|---|---|---|
| Qwen/Qwen2.5-0.5B-Instruct | `likelihood_mean` | 0.838 [0.723, 0.935] | eccentricity (0.759) | platt | 0.091 | 1 |
| Qwen/Qwen2.5-1.5B-Instruct | `likelihood_mean` | 0.813 [0.730, 0.891] | cocoa_p_true (0.810) | platt | 0.095 | 1 |
| Qwen/Qwen2.5-3B-Instruct | `p_true_zeroshot` | 0.851 [0.775, 0.918] | p_true_zeroshot (0.901) | isotonic | 0.219 -> 0.103 | 2 |
| Qwen/Qwen2.5-7B-Instruct | `mean_token_entropy` | 0.855 [0.780, 0.920] | p_true_zeroshot (0.859) | platt | 0.126 | 1 |

## Qwen/Qwen2.5-0.5B-Instruct
- **Chosen method:** `likelihood_mean` (baseline, needs logprobs, relative cost 1)
- **Why:** likelihood_mean (AUROC 0.744) is not significantly worse than the best, eccentricity (difference -0.015, 95 % interval [-0.191, +0.155]), and costs 12x less.
- **AUROC:** 0.838 [0.723, 0.935] on the held-out part
- **PRR:** 0.653
- **Calibration:** platt, ECE 0.091
- **Data:** triviaqa, 200 questions, 100 used to choose and fit

| Method | AUROC [95 % CI] | PRR |
|---|---|---|
| eccentricity | 0.759 [0.611, 0.899] | 0.612 |
| lexical_similarity | 0.757 [0.615, 0.874] | 0.505 |
| cocoa_p_true | 0.748 [0.619, 0.867] | 0.529 |
| **likelihood_mean** (chosen) | 0.744 [0.590, 0.870] | 0.495 |
| cocoa_msp | 0.723 [0.560, 0.873] | 0.574 |
| largest_cluster_share | 0.716 [0.556, 0.862] | 0.486 |
| discrete_semantic_entropy | 0.714 [0.551, 0.868] | 0.494 |
| num_semantic_sets | 0.713 [0.548, 0.863] | 0.485 |
| mean_token_entropy | 0.712 [0.564, 0.843] | 0.330 |
| deg_mat | 0.710 [0.541, 0.868] | 0.566 |
| semantic_entropy | 0.707 [0.536, 0.861] | 0.486 |
| eig_val_laplacian | 0.704 [0.535, 0.864] | 0.547 |
| msp | 0.701 [0.545, 0.838] | 0.475 |
| p_true_brainstorm | 0.699 [0.541, 0.831] | 0.418 |
| greedy_cluster_share | 0.694 [0.525, 0.849] | 0.457 |
| p_true_zeroshot | 0.654 [0.535, 0.784] | 0.148 |
| verbalized_2s | 0.603 [0.488, 0.710] | 0.101 |
| p_true_empirical | 0.581 [0.433, 0.727] | 0.141 |

## Qwen/Qwen2.5-1.5B-Instruct
- **Chosen method:** `likelihood_mean` (baseline, needs logprobs, relative cost 1)
- **Why:** likelihood_mean (AUROC 0.768) is not significantly worse than the best, cocoa_p_true (difference -0.042, 95 % interval [-0.135, +0.051]), and costs 13x less.
- **AUROC:** 0.813 [0.730, 0.891] on the held-out part
- **PRR:** 0.639
- **Calibration:** platt, ECE 0.095
- **Data:** triviaqa, 200 questions, 100 used to choose and fit

| Method | AUROC [95 % CI] | PRR |
|---|---|---|
| cocoa_p_true | 0.810 [0.722, 0.891] | 0.553 |
| p_true_zeroshot | 0.808 [0.716, 0.894] | 0.648 |
| **likelihood_mean** (chosen) | 0.768 [0.672, 0.859] | 0.589 |
| mean_token_entropy | 0.767 [0.669, 0.857] | 0.597 |
| p_true_brainstorm | 0.762 [0.663, 0.851] | 0.514 |
| discrete_semantic_entropy | 0.752 [0.647, 0.843] | 0.492 |
| largest_cluster_share | 0.751 [0.652, 0.842] | 0.493 |
| semantic_entropy | 0.751 [0.645, 0.839] | 0.492 |
| eig_val_laplacian | 0.745 [0.632, 0.841] | 0.468 |
| num_semantic_sets | 0.741 [0.629, 0.832] | 0.475 |
| p_true_empirical | 0.736 [0.645, 0.822] | 0.418 |
| deg_mat | 0.735 [0.622, 0.829] | 0.458 |
| greedy_cluster_share | 0.728 [0.618, 0.820] | 0.466 |
| msp | 0.724 [0.602, 0.824] | 0.519 |
| cocoa_msp | 0.713 [0.594, 0.812] | 0.433 |
| eccentricity | 0.697 [0.580, 0.803] | 0.401 |
| lexical_similarity | 0.694 [0.577, 0.795] | 0.423 |
| verbalized_2s | 0.554 [0.485, 0.620] | 0.089 |

## Qwen/Qwen2.5-3B-Instruct
- **Chosen method:** `p_true_zeroshot` (self_eval, needs logprobs, relative cost 2)
- **Why:** p_true_zeroshot has the highest AUROC (0.901); the tied methods are not cheaper.
- **AUROC:** 0.851 [0.775, 0.918] on the held-out part
- **PRR:** 0.722
- **Calibration:** isotonic, ECE 0.219 -> 0.103
- **Data:** triviaqa, 200 questions, 100 used to choose and fit

| Method | AUROC [95 % CI] | PRR |
|---|---|---|
| **p_true_zeroshot** (chosen) | 0.901 [0.836, 0.952] | 0.854 |
| p_true_empirical | 0.871 [0.800, 0.936] | 0.736 |
| p_true_brainstorm | 0.820 [0.736, 0.896] | 0.693 |
| mean_token_entropy | 0.808 [0.721, 0.883] | 0.644 |
| likelihood_mean | 0.780 [0.688, 0.864] | 0.595 |
| msp | 0.756 [0.665, 0.846] | 0.526 |
| greedy_cluster_share | 0.754 [0.672, 0.833] | 0.445 |
| semantic_entropy | 0.746 [0.661, 0.828] | 0.432 |
| discrete_semantic_entropy | 0.743 [0.657, 0.825] | 0.429 |
| largest_cluster_share | 0.743 [0.657, 0.825] | 0.428 |
| cocoa_p_true | 0.742 [0.640, 0.838] | 0.399 |
| lexical_similarity | 0.709 [0.609, 0.802] | 0.364 |
| cocoa_msp | 0.708 [0.605, 0.802] | 0.358 |
| verbalized_2s | 0.689 [0.605, 0.758] | 0.327 |

## Qwen/Qwen2.5-7B-Instruct
- **Chosen method:** `mean_token_entropy` (baseline, needs white_box, relative cost 1)
- **Why:** mean_token_entropy (AUROC 0.808) is not significantly worse than the best, p_true_zeroshot (difference -0.051, 95 % interval [-0.144, +0.043]), and costs 2x less.
- **AUROC:** 0.855 [0.780, 0.920] on the held-out part
- **PRR:** 0.779
- **Calibration:** platt, ECE 0.126
- **Data:** triviaqa, 200 questions, 100 used to choose and fit

| Method | AUROC [95 % CI] | PRR |
|---|---|---|
| p_true_zeroshot | 0.859 [0.777, 0.931] | 0.750 |
| p_true_brainstorm | 0.822 [0.732, 0.903] | 0.599 |
| **mean_token_entropy** (chosen) | 0.808 [0.713, 0.887] | 0.671 |
| likelihood_mean | 0.792 [0.700, 0.877] | 0.656 |
| msp | 0.787 [0.692, 0.874] | 0.648 |
| cocoa_p_true | 0.760 [0.664, 0.856] | 0.447 |
| discrete_semantic_entropy | 0.750 [0.660, 0.835] | 0.449 |
| semantic_entropy | 0.750 [0.660, 0.835] | 0.449 |
| largest_cluster_share | 0.749 [0.660, 0.833] | 0.448 |
| greedy_cluster_share | 0.744 [0.656, 0.829] | 0.443 |
| lexical_similarity | 0.741 [0.647, 0.836] | 0.438 |
| cocoa_msp | 0.731 [0.632, 0.830] | 0.416 |
| verbalized_2s | 0.704 [0.613, 0.786] | 0.358 |
