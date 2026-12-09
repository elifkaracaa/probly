# Data & labelling

*Numbers as of Monday 16 Nov.*

## Questions

We use the **TriviaQA** validation split (`mandarjoshi/trivia_qa`, `rc.nocontext`), short factual questions
with a list of accepted answers ("aliases"). 200 questions are drawn with a fixed seed (42), so every model
answers exactly the same questions in the same order.

## Generation: one cache per model, shared by every method

Each model answers every question once, and all methods score that same cache. This keeps the comparison
fair and saves compute: no method generates its own answers.

For every question the cache stores

| Field | What it is | Used by |
|---|---|---|
| `greedy_answer` | the answer every method judges (no randomness) | everyone |
| `greedy_ll_sum`, `greedy_ll_mean` | log likelihood of that answer, summed and per token | likelihood baselines |
| `greedy_token_logprobs`, `greedy_token_entropies` | log probability and entropy of every answer token | MSP, likelihood_mean, mean token entropy |
| `samples` (10), `samples_ll_mean`, `samples_ll_sum` | ten answers with temperature 0.7, with log likelihoods | agreement methods (SE, discrete SE, …), brainstorm p(True) |
| `correct`, `samples_correct` | correctness labels (below) | evaluation |

Settings, identical for all models: prompt *"Answer the following question with as few words as possible."*,
at most 32 new tokens, **generation stops at the first line break** (the models tend to answer and then keep
talking; only the tokens before the stop are scored, so the stored text and log likelihood describe the same
answer). Every cache has a `.meta.json` with the exact settings, library versions and the model's own
generation defaults (for Qwen2.5: `top_p=0.8`, `top_k=20`, `repetition_penalty=1.1`).

The token statistics are computed in `common/generation.py`, which reproduces the text, log likelihoods and
samples of probly's `HFTextGenerationSampler` exactly (`tests/test_generation.py`).

Re-create a cache (it saves after every question and resumes after an interruption):

    uv run python -m scripts.generate --model qwen1.5b --n 200
    uv run python -m scripts.label    --model qwen1.5b --n 200

**Precision matters.** Moving the 0.5B model from bfloat16 to float32 changed 9 of the first 50 greedy answers
(correct answers 12 → 8). Where a small model is torn between two answers, rounding decides. We fixed float32
beforehand rather than choosing by accuracy; the precision of every run is in its meta file.

## Correctness labels

An answer counts as **correct** if, after lowercasing and removing punctuation and articles, one of the
aliases appears in it as whole words (`common/correctness.py`). This is the usual TriviaQA evaluation and
handles full-sentence answers ("The Red Badge of Courage was set during the American Civil War").

| Model | Correct (greedy) | Correct (samples) |
|---|---|---|
| Qwen2.5-0.5B-Instruct | 38 / 200 = **19 %** | 20 % |
| Qwen2.5-1.5B-Instruct | 75 / 200 = **38 %** | 35 % |
| Qwen2.5-3B-Instruct | 97 / 200 = **49 %** | 46 % |
| Qwen2.5-7B-Instruct (float16) | 118 / 200 = **59 %** | 57 % |

Accuracy rises steadily with model size; 1.5B and larger fall in the 30–70 % range where both correct and
wrong answers are frequent enough to evaluate uncertainty. 7B had to run in float16 (see "Models & cost"),
so it is not fully comparable with the float32 runs.

The cross-family runs (TriviaQA-200, float32, the project's v3 generation defaults: temperature 0.7,
top_p 1.0, top_k 0, repetition_penalty 1.0) give:

| Model | Correct (greedy) | Correct (samples) |
|---|---|---|
| Qwen3-1.7B | 50 / 200 = **25 %** | 22 % |
| Llama-3.2-1B-Instruct | 67 / 200 = **34 %** | 27 % |
| Gemma-3-1B-it | 54 / 200 = **27 %** | 25 % |
| Phi-4-mini-instruct | 96 / 200 = **48 %** | 43 % |
| Ollama qwen2.5:0.5b (text-only backend) | 35 / 200 = **18 %** | 16 % |

These are not directly comparable with the Qwen2.5 table above, which used Qwen's own sampling settings.

## Label error rate (hand check)

Per model, 30 answers are checked by hand (15 labelled correct, 15 labelled wrong; split between two
people, `scripts/manual_check.py`). Because labels "correct" are over-sampled, the error rate is weighted
by how often each label occurs in the whole file.

| Model | Checked | Labelled correct, actually wrong | Labelled wrong, actually correct | Label error rate |
|---|---|---|---|---|
| 0.5B | 30 | 13 % (2 of 15) | 0 % | **2.5 %** |
| 1.5B | 30 | 0 % | 13 % (2 of 15) | **8.3 %** |

The two models fail in opposite directions: the 0.5B model repeats the question, and some aliases are words
from the question, so a few wrong answers count as correct; the 1.5B model gives short correct answers that
no alias matches, so a few correct answers count as wrong. With 30 answers per model each error rate rests on
two answers, so read them as "a few percent", not as exact values. 3B and 7B were not checked by hand.

### New model families (9 Dec)

For the cross-family runs, 50 answers per model were checked on the `triviaqa_200` caches (25 labelled correct,
25 labelled wrong; `TOTAL_CHECKED = 50` set locally for the run, as the plan asks for 50). One person checked
all four models; the saved parts are `data/<model>/triviaqa_200.manual_check_part{1,2}.json`.

| Model | Checked | Labelled correct, actually wrong | Labelled wrong, actually correct | Label error rate |
|---|---|---|---|---|
| Qwen3-1.7B | 50 | 0 % | 0 % | **0.0 %** |
| Llama-3.2-1B | 50 | 4 % (1 of 25) | 0 % | **1.3 %** |
| Gemma-3-1B | 50 | 0 % | 0 % | **0.0 %** |
| Phi-4-mini | 50 | 0 % | 4 % (1 of 25) | **2.1 %** |

All four are below the proposed 5 % threshold (decision point 1), so the new-family labels are used as they
are. The two errors are the known weaknesses below:

- **Llama id 133** (*"How many medals did the United States win at the 2010 Winter Olympics?"*, answer 37):
  *"Gold: 37, Silver: 29, Bronze: 32."* counts as correct because "37" appears in it, but the answer claims 37
  gold medals and its numbers add up to 98. A number inside a longer answer can match by chance.
- **Phi id 11** (*"What are marram, fescue, and rye?"*): *"Grasses."* counts as wrong because the only alias is
  "Types of grass" (weakness 2). The same question fails on Llama and Gemma in the smoke check.

Judged by the same rules as above: too general answers are wrong (Phi id 121, *"Small town in California"*
for Bodega Bay; the automatic label agrees), and full-sentence answers are correct when they name the answer
(Qwen3 id 168 *"… better known as the Dalai Lama."*, Qwen3 id 157 *"Sophomore is the second year."*).
Gemma sometimes starts with a preamble that the newline stop cuts off (id 4, *"Here's a concise answer:"*);
those answers are wrong and are labelled wrong.

An earlier check on a separate 50-question smoke run (5 Dec, every row checked, unweighted) gave Llama 6.0 %
(3 of 50) and Gemma 2.0 % (1 of 50), with the same kinds of errors. Read all of these as "a few percent":
each rate rests on one to three answers.

## Known weaknesses of alias matching

1. **Loose aliases accept wrong answers.** TriviaQA lists "Nixon pardon" as an answer for Gerald Ford, and
   "Earth pig" for *"What animal's name means earth pig in Dutch?"* (answer: aardvark). Some aliases even
   repeat words of the question: *"In Nabokov's Lolita, what is Lolita's real name?"* has the alias "Lolita",
   so *"Lolita's real name is Liza Minnelli"* counts as correct; the same happens with "Oswald Chesterfield
   Cobblepot" (answer: the Penguin). A model that just repeats the question is then labelled correct.
2. **Short correct answers are missed.** *"The Maine."* is correct for the battleship sunk in Havana in 1898,
   but every alias is longer ("USS Maine", "Battleship Maine"), so none appears inside the answer. This
   happens more often with the larger model, whose answers are shorter, so its accuracy is probably
   somewhat underestimated.
3. **Too general answers** ("a coastal town in California" for Bodega Bay) are judged wrong by hand; the
   rule agrees here, but would not if an alias were just "California".

Turning the rule around (also accept answers contained in an alias) would fix 2 but accept too general
answers like "California", so we keep the rule and treat these as open questions. Two fixes for next week:
ignore aliases that already appear in the question (fixes the "Lolita" case), and an NLI or model-judge check
against the canonical answer, compared with the 60 hand labels.

## Second dataset: MMLU (first look)

`--dataset mmlu` loads LM-Polygraph's prepared MMLU (`LM-Polygraph/mmlu`, config `continuation`: a 5-shot
prompt per subject and the gold letter). Two things had to change for chat models:

- Sent unchanged, the instruct model treats the few-shot prompt as a chat message and starts explaining
  ("Let's analyze each option step-by-step:"), never reaching a letter. We put one line in front:
  *"Reply with only the letter (A, B, C or D) of the correct answer."*
- Correctness is the exact letter (`is_correct_letter`, also accepts "The answer is B."). Alias matching
  cannot be used: its normalisation deletes the article "a", which is also option A.

Qwen2.5-0.5B on 100 questions: **24 % correct, i.e. chance level**. It answers "A" 68 times (B 5, C 1, D 26)
while the gold letters are spread evenly, a strong position bias. The model is consistently wrong, the hardest
case for agreement methods, so MMLU is only worth running from 1.5B on.
