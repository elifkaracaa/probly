"""Score the answer pairs of many questions in shared NLI batches.

Two savings over one ``pairwise_nli`` call per question:

* identical answers are sent to the model only once (``deduplicate=True``, the default), and a pair of
  identical answers is entailment without a model call;
* the pairs of all questions share model batches, so batches stay full even when one question has
  only a few distinct answers.

The matrices are the same as with one call per question.
"""

from __future__ import annotations

import time

import torch

from probly.representer.semantic_clustering.huggingface import HFGreedySemanticClusterer

NLI_MODEL_NAME = "microsoft/deberta-base-mnli"
GROUPS = [
    ["Paris", "Paris", "Paris", "It is Paris.", "Lyon"],
    ["1969", "1969", "In 1969.", "1972", "1969"],
    ["Jupiter", "Saturn", "Jupiter", "Jupiter", "Jupiter."],
]


def main() -> None:
    clusterer = HFGreedySemanticClusterer.from_model_name(NLI_MODEL_NAME)

    start = time.perf_counter()
    for group in GROUPS:
        clusterer.pairwise_nli(group, deduplicate=False)
    seconds_plain = time.perf_counter() - start

    start = time.perf_counter()
    together = clusterer.pairwise_nli_many(GROUPS)
    seconds_shared = time.perf_counter() - start

    for group, shared in zip(GROUPS, together, strict=True):
        distinct = len(set(group))
        scored, total = distinct * (distinct - 1), len(group) * (len(group) - 1)
        alone = clusterer.pairwise_nli(group)  # one deduplicated call for this question only
        difference = torch.nan_to_num(alone - shared).abs().max().item()
        print(f"{group}: {scored} of {total} pairs scored; largest difference to a call per question: {difference:.1e}")
    print(f"every pair, one call per question: {seconds_plain:.2f} s; deduplicated, shared batches: {seconds_shared:.2f} s")

if __name__ == "__main__":
    main()
