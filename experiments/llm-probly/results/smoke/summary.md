# Smoke test of the generation backend

| model | passed | correct (greedy) | mean tokens | hit limit | TF max diff | s/question | quirks |
|---|---|---|---|---|---|---|---|
| gemma3-1b | yes | 1/5 | 3.6 | 0/20 | 1.4e-05 | 2.54 | template has BOS: without G3 the prompt gets a second one; own sampling settings (ignored by the backend): top_p=0.95, top_k=64 |
| llama3.2-1b | yes | 2/5 | 3.4 | 0/20 | 4.8e-06 | 3.97 | template has BOS: without G3 the prompt gets a second one; no pad token: EOS used as pad; own sampling settings (ignored by the backend): temperature=0.6, top_p=0.9 |
| olmo2-1b | yes | 1/5 | 1.8 | 0/20 | 1.5e+01 | 4.35 | teacher forcing disagrees on 1/5 greedy answers: the text re-tokenizes into other tokens than were generated (rescoring by text is not exact for this tokenizer) |
| phi4-mini | yes | 2/5 | 3.8 | 0/20 | 8.0e-06 | 11.05 | no pad token: EOS used as pad |
| qwen3-1.7b | yes | 1/5 | 2.2 | 0/20 | 8.2e-06 | 5.31 | think block in the prompt; own sampling settings (ignored by the backend): temperature=0.6, top_p=0.95, top_k=20 |
