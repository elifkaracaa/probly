# Semantic models

Which model builds the semantic space? TriviaQA-200, matrices from existing caches (no LLM run); written by `scripts/compare_semantic_models.py`. Reference: deberta-large (the benchmark default). "SE vs reference" is the paired bootstrap difference of SE AUROC (positive = better than the reference; tie = the 95 % interval contains 0). Spearman compares the scores per question, ARI the sample clusters per question (1 = same partition), averaged over the questions. s/question is stored with each matrix cache and was measured on the machine that built it, so it is not comparable between rows. Under embeddings the graph measures (EigVal, DegMat, Ecc) read the cosine, not the threshold, so the two mpnet rows share them; only SE, DSE, NumSets and the clusters depend on the threshold.

## qwen0.5b (200 questions, accuracy 0.19)

| semantic model | SE | DSE | NumSets | EigVal | DegMat | Ecc | SE vs reference | s/question |
|---|---|---|---|---|---|---|---|---|
| deberta-large | 0.741 [0.64-0.83] | 0.751 | 0.759 | 0.758 | 0.751 | 0.753 | reference | 0.67 |
| deberta-base | 0.737 [0.63-0.83] | 0.746 | 0.754 | 0.750 | 0.738 | 0.729 | -0.004 [-0.026, +0.017] tie | 0.22 |
| roberta-large | 0.745 [0.63-0.84] | 0.755 | 0.766 | 0.756 | 0.746 | 0.744 | +0.004 [-0.013, +0.020] tie | 1.23 |
| mpnet @ 0.9 | 0.743 [0.64-0.83] | 0.755 | 0.763 | 0.782 | 0.779 | 0.762 | +0.002 [-0.076, +0.082] tie | 0.04 |
| mpnet @ 0.8 | 0.736 [0.64-0.82] | 0.746 | 0.752 | 0.782 | 0.779 | 0.762 | -0.005 [-0.107, +0.093] tie | 0.05 |

| semantic model | Spearman SE | Spearman EigVal | mean ARI | same clusters | mean clusters | matrices |
|---|---|---|---|---|---|---|
| deberta-large | 1.000 | 1.000 | 1.000 | 100% | 5.05 | benchmark cache |
| deberta-base | 0.968 | 0.974 | 0.793 | 60% | 5.01 | NLI setup study (checked against the benchmark) |
| roberta-large | 0.973 | 0.978 | 0.841 | 66% | 4.99 | benchmark cache |
| mpnet @ 0.9 | 0.709 | 0.445 | 0.554 | 30% | 5.53 | benchmark cache |
| mpnet @ 0.8 | 0.501 | 0.445 | 0.398 | 19% | 4.04 | benchmark cache |

## qwen1.5b (200 questions, accuracy 0.38)

| semantic model | SE | DSE | NumSets | EigVal | DegMat | Ecc | SE vs reference | s/question |
|---|---|---|---|---|---|---|---|---|
| deberta-large | 0.780 [0.72-0.83] | 0.779 | 0.775 | 0.784 | 0.779 | 0.746 | reference | 0.43 |
| deberta-base | 0.785 [0.72-0.84] | 0.783 | 0.777 | 0.782 | 0.779 | 0.752 | +0.004 [-0.019, +0.030] tie | 0.07 |
| roberta-large | 0.772 [0.71-0.83] | 0.773 | 0.769 | 0.777 | 0.772 | 0.753 | -0.008 [-0.026, +0.010] tie | 0.30 |
| mpnet @ 0.9 | 0.748 [0.68-0.81] | 0.749 | 0.748 | 0.759 | 0.760 | 0.742 | -0.032 [-0.073, +0.009] tie | 0.03 |
| mpnet @ 0.8 | 0.750 [0.68-0.81] | 0.752 | 0.753 | 0.760 | 0.761 | 0.743 | -0.030 [-0.077, +0.016] tie | 0.02 |

| semantic model | Spearman SE | Spearman EigVal | mean ARI | same clusters | mean clusters | matrices |
|---|---|---|---|---|---|---|
| deberta-large | 1.000 | 1.000 | 1.000 | 100% | 3.08 | benchmark cache |
| deberta-base | 0.956 | 0.984 | 0.897 | 82% | 3.04 | NLI setup study (checked against the benchmark) |
| roberta-large | 0.976 | 0.989 | 0.927 | 84% | 3.05 | benchmark cache |
| mpnet @ 0.9 | 0.830 | 0.821 | 0.717 | 53% | 3.60 | benchmark cache |
| mpnet @ 0.8 | 0.761 | 0.821 | 0.680 | 50% | 3.05 | benchmark cache |
