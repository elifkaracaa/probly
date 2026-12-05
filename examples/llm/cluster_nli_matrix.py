"""Cluster answers by meaning from a shared NLI matrix, without another NLI call.

``pairwise_nli`` scores every pair once; ``cluster_nli_matrix`` applies the same greedy rule as the
clusterer itself to that matrix. So the clusters for semantic entropy and the soft agreement for
graph-based measures can both come from one NLI pass.
"""

from __future__ import annotations

import numpy as np
import torch

from probly.representation.text_generation.torch import TorchTextGeneration
from probly.representer.semantic_clustering.huggingface import HFGreedySemanticClusterer

NLI_MODEL_NAME = "microsoft/deberta-base-mnli"
ANSWERS = ["Paris", "It is Paris.", "Lyon", "Paris, France", "Marseille"]


def main() -> None:
    clusterer = HFGreedySemanticClusterer.from_model_name(NLI_MODEL_NAME)

    matrix = clusterer.pairwise_nli(ANSWERS)
    from_matrix = HFGreedySemanticClusterer.cluster_nli_matrix(matrix)

    generation = TorchTextGeneration(
        text=np.asarray(ANSWERS, dtype=object), log_likelihood=torch.zeros(len(ANSWERS))
    )
    direct = clusterer(generation, axis=0).group_ids

    print("answers:      ", ANSWERS)
    print("from matrix:  ", from_matrix.tolist())
    print("direct (NLI): ", direct.tolist())
    print("same clusters:", torch.equal(from_matrix, direct))


if __name__ == "__main__":
    main()
