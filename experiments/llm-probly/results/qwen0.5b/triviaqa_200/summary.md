Run `qwen0.5b/triviaqa_200`, 200 questions, precision float32

| method | family | access | cost | status | auroc | ci_low | ci_high | vs_best | d_auroc | d_ci_low | d_ci_high | aurc | prr | ece | n_failed | coverage | seconds_per_question |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cocoa_msp | hybrid | logprobs | 12 | ok | 0.722 | 0.614 | 0.819 | tied | -0.073 | -0.162 | 0.019 | 0.698 | 0.479 |  | 0 |  | 0.000 |
| cocoa_p_true | hybrid | logprobs | 13 | ok | 0.734 | 0.642 | 0.816 | tied | -0.060 | -0.159 | 0.029 | 0.704 | 0.468 |  | 0 |  | 0.113 |
| deg_mat | agreement | text_only | 12 | ok | 0.751 | 0.650 | 0.839 | tied | -0.043 | -0.136 | 0.051 | 0.686 | 0.514 |  | 0 |  | 0.000 |
| discrete_semantic_entropy | agreement | text_only | 12 | ok | 0.751 | 0.646 | 0.839 | tied | -0.044 | -0.137 | 0.054 | 0.680 | 0.520 |  | 0 |  | 0.000 |
| dummy_random | baseline | text_only | 1 | ok | 0.567 | 0.467 | 0.669 | worse | -0.227 | -0.365 | -0.085 | 0.771 | 0.160 |  | 0 |  | 0.000 |
| eccentricity | agreement | text_only | 12 | ok | 0.753 | 0.653 | 0.839 | tied | -0.041 | -0.128 | 0.054 | 0.681 | 0.517 |  | 0 |  | 0.000 |
| eig_val_laplacian | agreement | text_only | 12 | ok | 0.758 | 0.649 | 0.844 | tied | -0.036 | -0.129 | 0.058 | 0.674 | 0.530 |  | 0 |  | 0.000 |
| greedy_cluster_share | agreement | text_only | 12 | ok | 0.758 | 0.655 | 0.845 | tied | -0.036 | -0.128 | 0.056 | 0.679 | 0.517 |  | 0 |  | 0.000 |
| largest_cluster_share | agreement | text_only | 12 | ok | 0.738 | 0.636 | 0.829 | tied | -0.056 | -0.155 | 0.044 | 0.688 | 0.500 |  | 0 |  | 0.000 |
| lexical_similarity | agreement | text_only | 11 | ok | 0.757 | 0.663 | 0.839 | tied | -0.038 | -0.103 | 0.031 | 0.692 | 0.467 |  | 0 |  | 0.001 |
| likelihood_mean | baseline | logprobs | 1 | ok | 0.794 | 0.707 | 0.878 | best | 0.000 | 0.000 | 0.000 | 0.674 | 0.583 |  | 0 |  | 0.000 |
| mean_token_entropy | baseline | white_box | 1 | ok | 0.778 | 0.689 | 0.863 | tied | -0.017 | -0.059 | 0.024 | 0.674 | 0.532 |  | 0 |  | 0.000 |
| msp | baseline | logprobs | 1 | ok | 0.684 | 0.579 | 0.783 | worse | -0.110 | -0.186 | -0.031 | 0.719 | 0.427 |  | 0 |  | 0.000 |
| num_semantic_sets | agreement | text_only | 12 | ok | 0.759 | 0.657 | 0.847 | tied | -0.036 | -0.129 | 0.064 | 0.676 | 0.530 |  | 0 |  | 0.001 |
| p_true_brainstorm | self_eval | logprobs | 12 | ok | 0.685 | 0.588 | 0.769 | worse | -0.109 | -0.208 | -0.013 | 0.730 | 0.291 | 0.662 | 0 | 1.000 | 0.293 |
| p_true_empirical | self_eval | text_only | 11 | ok | 0.643 | 0.565 | 0.718 | worse | -0.152 | -0.251 | -0.055 | 0.753 | 0.152 | 0.696 | 0 | 0.927 | 0.888 |
| p_true_zeroshot | self_eval | logprobs | 2 | ok | 0.669 | 0.581 | 0.751 | worse | -0.126 | -0.232 | -0.028 | 0.744 | 0.275 | 0.690 | 0 | 1.000 | 0.113 |
| semantic_entropy | agreement | logprobs | 12 | ok | 0.741 | 0.636 | 0.831 | tied | -0.053 | -0.149 | 0.045 | 0.686 | 0.510 |  | 0 |  | 0.000 |
| verbalized_2s | self_eval | text_only | 2 | ok | 0.584 | 0.505 | 0.658 | worse | -0.211 | -0.319 | -0.105 | 0.777 | 0.090 | 0.722 | 0 |  | 0.218 |
