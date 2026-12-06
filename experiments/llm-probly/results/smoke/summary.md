# Smoke test of the generation backend

| model | passed | correct (greedy) | mean tokens | hit limit | TF max diff | s/question | quirks |
|---|---|---|---|---|---|---|---|
| olmo2-1b | yes | 1/5 | 1.8 | 0/20 | 1.5e+01 | 4.35 | teacher forcing disagrees on 1/5 greedy answers: the text re-tokenizes into other tokens than were generated (rescoring by text is not exact for this tokenizer) |
| qwen3-1.7b | yes | 1/5 | 2.2 | 0/20 | 8.2e-06 | 5.31 | think block in the prompt; own sampling settings (ignored since G2): temperature=0.6, top_p=0.95, top_k=20 |
