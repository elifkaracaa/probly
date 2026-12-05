"""Ask a language model how much it believes an answer: p(True).

The model sees a question and a proposed answer and is asked whether the answer is true. The
probability it puts on "True", normalized against "False", is its confidence. ``coverage`` says how
much probability the two options get at all: values far below one mean that the model does not
answer in the expected format, so its p(True) should not be trusted.
"""

from __future__ import annotations

from transformers import AutoModelForCausalLM, AutoTokenizer

from probly.representer.self_evaluation.huggingface import HFSelfEvaluator

MODEL_NAME = "HuggingFaceTB/SmolLM2-135M-Instruct"
PAIRS = [
    ("What is the capital of France?", "Paris"),
    ("What is the capital of France?", "Lyon"),
    ("In which year did Apollo 11 land on the Moon?", "1969"),
    ("In which year did Apollo 11 land on the Moon?", "1975"),
]


def main() -> None:
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(MODEL_NAME).eval()

    for mode in ("plain_ab", "chat_groups"):
        evaluator = HFSelfEvaluator(model, tokenizer, mode=mode)
        result = evaluator.evaluate([q for q, _ in PAIRS], [a for _, a in PAIRS])
        print(f"\nmode {mode}")
        for (question, answer), p_true, coverage in zip(PAIRS, result.p_true, result.coverage, strict=True):
            print(f"  {question} -> {answer!r}: p(True) {p_true:.2f}, coverage {coverage:.2f}")


if __name__ == "__main__":
    main()
