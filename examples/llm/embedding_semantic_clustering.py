"""Cluster answers with sentence embeddings instead of an NLI model.

``HFEmbeddingSemanticClusterer`` embeds every answer once and compares answers by cosine similarity,
which is much cheaper than running a cross-encoder on every ordered pair. It is a drop-in for the
NLI clusterer: ``pairwise_nli``, ``pairwise_nli_many``, ``cluster_nli_matrix`` and calling it on a
generation work the same way. Two answers share a cluster when their cosine similarity is above
the threshold.
"""

from __future__ import annotations

from probly.representer.semantic_clustering.huggingface import (
    HFEmbeddingSemanticClusterer,
    HFGreedySemanticClusterer,
)

NLI_MODEL_NAME = "microsoft/deberta-base-mnli"
ANSWERS = ["Paris", "It is Paris.", "Paris, France", "Lyon", "The capital is Lyon."]


def main() -> None:
    nli = HFGreedySemanticClusterer.from_model_name(NLI_MODEL_NAME)
    print("NLI clusters:              ", nli.cluster_nli_matrix(nli.pairwise_nli(ANSWERS)).tolist())

    embedding = HFEmbeddingSemanticClusterer.from_model_name()  # sentence-transformers/all-mpnet-base-v2
    cosine = embedding.embed(ANSWERS) @ embedding.embed(ANSWERS).T
    print("cosine similarity to the first answer:", [round(float(c), 2) for c in cosine[0]])
    for threshold in (0.8, 0.9):
        embedding.threshold = threshold
        clusters = embedding.cluster_nli_matrix(embedding.pairwise_nli(ANSWERS))
        print(f"embedding clusters (t = {threshold}):", clusters.tolist())


if __name__ == "__main__":
    main()
