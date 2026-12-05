"""Score every ordered pair of sampled answers once with an NLI model.

The matrix holds the probabilities of contradiction, neutral and entailment for every ordered pair
of answers. Methods that need semantic agreement (semantic entropy, discrete semantic entropy,
graph-based measures) can all read this one matrix instead of calling the NLI model again.
"""

from __future__ import annotations

from probly.representer.semantic_clustering.huggingface import NLI_LABELS, HFGreedySemanticClusterer

NLI_MODEL_NAME = "microsoft/deberta-base-mnli"
QUESTION = "What is the capital of France?"
ANSWERS = ["Paris", "It is Paris.", "Lyon"]


def main() -> None:
    clusterer = HFGreedySemanticClusterer.from_model_name(NLI_MODEL_NAME)
    matrix = clusterer.pairwise_nli(ANSWERS, context=QUESTION)

    print(f"Question: {QUESTION}")
    for a, premise in enumerate(ANSWERS):
        for b, hypothesis in enumerate(ANSWERS):
            if a == b:
                continue
            probabilities = ", ".join(f"{label} {p:.2f}" for label, p in zip(NLI_LABELS, matrix[a, b], strict=True))
            print(f"{premise!r} -> {hypothesis!r}: {probabilities}")


if __name__ == "__main__":
    main()
