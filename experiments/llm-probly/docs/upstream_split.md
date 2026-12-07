# Upstream split of the fork's library code

The fork adds library code to probly that the experiments need but that is useful on its own:
9 files, about +1600 lines in `src/`, `tests/` and `examples/` (`git diff upstream/main...main`).
To keep it reviewable for upstream ([pwhofman/probly](https://github.com/pwhofman/probly)), it is
split into 5 branches on upstream `main`. Each branch has complete docstrings (the API reference is
generated from them), a runnable script in `examples/llm/`, tests, and passes `prek`.

The branches are pushed to this fork only. **No pull request is opened to upstream.**

Base: upstream `main` at `95154d91` ("Add an interactive Hurricane Milton demo to the docs (#730)").
Upstream did not change `semantic_clustering/huggingface.py`, its tests or `embedder/huggingface.py`
since the fork's last sync, so the fork's versions apply unchanged.

## The branches

Branches 1–4 all change `src/probly/representer/semantic_clustering/huggingface.py` and build on each
other, so they form a stack: each starts from the previous one. Branch 5 is independent.

| # | Branch | Based on | Adds | Example | Representer tests |
|---|---|---|---|---|---|
| 1 | `split/1-pairwise-nli` | upstream `main` | `pairwise_nli(statements, context=...)`: contradiction / neutral / entailment probabilities for every ordered pair, in one `(n, n, 3)` matrix; `NLI_LABELS`; output columns mapped by the label names in `config.id2label`, so a model with another label order gives the same layout | `pairwise_nli.py` | 123 passed |
| 2 | `split/2-nli-dedup-batching` | branch 1 | `deduplicate=True`: identical statements go to the model once, identical pairs are entailment without a model call (`unique_statements`, `expand_unique_nli`); `pairwise_nli_many`: the pairs of many groups share model batches, sorted by length | `pairwise_nli_many.py` | 129 passed |
| 3 | `split/3-cluster-nli-matrix` | branch 2 | `HFGreedySemanticClusterer.cluster_nli_matrix`: the clusterer's greedy rule applied to a shared matrix, so clusters need no further NLI call | `cluster_nli_matrix.py` | 132 passed |
| 4 | `split/4-embedding-clusterer` | branch 3 | `HFEmbeddingSemanticClusterer` (a drop-in for the NLI clusterer that compares sentence embeddings by cosine similarity) and `cosine_to_nli_probabilities` | `embedding_semantic_clustering.py` | 140 passed |
| 5 | `split/5-self-evaluation` | upstream `main` | `probly.representer.self_evaluation`: `HFSelfEvaluator`, p(True) of a causal LM in its own answer, with coverage (`plain_ab` and `chat_groups` modes); option token ids are read in context (after the prompt), and `min_coverage` turns answers with too little coverage into `p_true = nan` (from #147) | `self_evaluation.py` | 167 passed |

Test counts are `pytest tests/probly/representer` on each branch.

Why a stack and not five independent branches: the embedding clusterer (4) uses `pairwise_nli` (1),
`pairwise_nli_many` and deduplication (2) and `cluster_nli_matrix` (3), and 2 and 3 extend the API of 1.
Upstream would review and merge them in order 1 → 2 → 3 → 4; 5 can go at any time.

## Checks

- **Nothing lost or changed:** branch 4 has exactly the fork's `semantic_clustering/huggingface.py`,
  its two test files and `embedder/huggingface.py`; branch 5 has exactly the fork's
  `self_evaluation` module and tests (`git diff main split/4-embedding-clusterer -- <path>` is empty).
- **One test differs on the way:** `test_pairwise_nli_deduplicate_all_identical_needs_no_model_call`
  calls `cluster_nli_matrix`, which only exists from branch 3. On branch 2 it checks the same thing
  directly (every pair of identical answers is entailment `[0, 0, 1]`); branch 3 restores the fork's version.
- `prek run` passes on the files of every branch (ruff, ruff format, ty, the backend naming check).
- The examples download models (an NLI model, all-mpnet-base-v2 or SmolLM2-135M-Instruct), like
  upstream's other scripts in `examples/llm/`, which the docs gallery skips for that reason.

## What stays in the fork

- `examples/llm_pipeline/`: it reads the experiment's model profiles (`experiments/llm-probly/profiles/`),
  so it is not usable without the benchmark.
- Everything under `experiments/llm-probly/`, including the checks of `common/semantic_checks.py` and
  the agreement channel of `common/nli_matrix.py` (they read the benchmark's settings and caches).

## Recreating or updating the branches

When upstream moves on, rebase the stack in order:

```bash
git fetch upstream
git rebase upstream/main split/1-pairwise-nli
git rebase split/1-pairwise-nli split/2-nli-dedup-batching
git rebase split/2-nli-dedup-batching split/3-cluster-nli-matrix
git rebase split/3-cluster-nli-matrix split/4-embedding-clusterer
git rebase upstream/main split/5-self-evaluation
```

Then run `uv run prek run --all-files` and `uv run pytest tests/probly/representer` on each branch.
If the fork's library code changes later, the change belongs on the branch of its piece and on every
branch above it in the stack.
