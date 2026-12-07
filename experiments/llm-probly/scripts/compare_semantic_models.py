"""Compare the semantic models that build the semantic space of the semantic methods.

The semantic methods (SE, discrete SE, the graph measures) all read one matrix per question that a
semantic model builds: an NLI model, or a sentence embedder with a cosine threshold. This script
asks how much the results depend on that choice. For each LLM (``--models``, TriviaQA-200 by
default) and each semantic setup in ``SETUPS`` it reports

1. the AUROC of every semantic score, with a bootstrap interval for SE, and the paired bootstrap
   difference of SE against the reference (deberta-large, the benchmark default);
2. how far the setup agrees with the reference on the same questions: Spearman correlation of the
   SE and EigVal scores, and the adjusted Rand index (ARI) of the sample clusters, averaged over
   the questions, plus the share of questions with exactly the same clusters.

No LLM runs. Matrices come from existing caches where they exist:

- the benchmark's caches ``data/<model>/<dataset>_<n>.nli.<tag>.npz`` when their fingerprints match;
- deberta-base from the NLI setup study (``results/nli_setups/<model>_deberta-base.nli.npz``). Its files
  have no fingerprints, so they are used only after checking that the study's deberta-large matrices
  equal the benchmark's fingerprinted ones (then both came from the same samples). The benchmark's
  own deberta-base file keeps its old format, because the study's hand-label weights read it.

Everything else (a third NLI model, another threshold) is computed once through the benchmark's
pipeline (``methods._se_common.prepare_matrices``), so each newly loaded model goes through the
checks of ``common/semantic_checks.py`` and its matrices are cached for later runs.

Run from ``experiments/llm-probly``::

    uv run python -m scripts.compare_semantic_models

Writes ``results/semantic_models.md`` and ``results/semantic_models.json``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
from typing import TYPE_CHECKING

from common.data import cache_path, load_jsonl
from common.evaluate import auroc, bootstrap_auroc, paired_bootstrap
from common.nli_matrix import (
    NliSettings,
    cached_nli_seconds,
    load_nli_cache,
    matrix_fingerprint,
    nli_cache_path,
    read_cached_matrices,
    set_nli_cache_file,
    set_nli_settings,
)
from common.semantic_scores import cluster_ids, scores_from_matrix
from methods import _se_common
from methods._cache_baselines import field
import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score
import torch

if TYPE_CHECKING:
    from collections.abc import Sequence

ROOT = Path(__file__).resolve().parents[1]
STUDY_DIR = ROOT / "results" / "nli_setups"
OUT = ROOT / "results" / "semantic_models"

SETUPS: dict[str, NliSettings] = {
    "deberta-large": NliSettings(model="deberta-large"),
    "deberta-base": NliSettings(model="deberta-base"),
    "roberta-large": NliSettings(model="roberta-large"),
    "mpnet @ 0.9": NliSettings(backend="embedding", threshold=0.9),
    "mpnet @ 0.8": NliSettings(backend="embedding", threshold=0.8),
}
"""The semantic setups compared: three NLI models and the embedding backend at two thresholds."""

REFERENCE = "deberta-large"
"""Setup the others are compared with: the benchmark default."""

SCORES = (
    "semantic_entropy",
    "discrete_semantic_entropy",
    "num_semantic_sets",
    "eig_val_laplacian",
    "deg_mat",
    "eccentricity",
)
SHORT = {
    "semantic_entropy": "SE",
    "discrete_semantic_entropy": "DSE",
    "num_semantic_sets": "NumSets",
    "eig_val_laplacian": "EigVal",
    "deg_mat": "DegMat",
    "eccentricity": "Ecc",
}


def checked_cache(path: Path, rows: Sequence[dict], settings: NliSettings) -> list[torch.Tensor] | None:
    """Matrices of a benchmark cache if it has an entry for every row with the row's fingerprint."""
    cached = read_cached_matrices(path, settings) if path.exists() else {}
    matrices = []
    for i, row in enumerate(rows):
        if i not in cached or cached[i][0] != matrix_fingerprint(row, settings):
            return None
        matrices.append(cached[i][1])
    return matrices


def study_matrices(model: str, rows: Sequence[dict], settings: NliSettings) -> list[torch.Tensor] | None:
    """Matrices of the NLI setup study for this setup, if the study ran on the same samples.

    The study files have no fingerprints. They are trusted only if the study's deberta-large
    matrices equal the benchmark's fingerprinted deberta-large matrices for every question.
    """
    path = STUDY_DIR / f"{model}_{settings.tag}.nli.npz"
    study_large = STUDY_DIR / f"{model}_deberta-large.nli.npz"
    if not path.exists() or not study_large.exists():
        return None
    reference = checked_cache(nli_cache_path(cache_path(model, len(rows)), SETUPS[REFERENCE]), rows, SETUPS[REFERENCE])
    study = load_nli_cache(study_large)["matrices"]
    if reference is None or len(study) < len(rows):
        return None
    for a, b in zip((torch.as_tensor(m) for m in study), reference, strict=False):
        if a.shape != b.shape or not torch.allclose(a.nan_to_num(), b.nan_to_num(), atol=1e-4):
            return None
    matrices = load_nli_cache(path)["matrices"]
    if len(matrices) < len(rows):
        return None
    return [torch.as_tensor(m) for m in matrices[: len(rows)]]


def setup_matrices(model: str, rows: list[dict], settings: NliSettings) -> tuple[list[torch.Tensor], float | None, str]:
    """Matrices of all rows under one setup, the seconds per question and where they came from."""
    path = nli_cache_path(cache_path(model, len(rows)), settings)
    legacy = settings.tag == "deberta-base"  # old-format file without fingerprints, see the module docstring
    cached = None if legacy else checked_cache(path, rows, settings)
    if cached is not None:
        return cached, cached_nli_seconds(path), "benchmark cache"
    study = study_matrices(model, rows, settings)
    if study is not None:
        study_path = STUDY_DIR / f"{model}_{settings.tag}.nli.npz"
        return study, cached_nli_seconds(study_path), "NLI setup study (checked against the benchmark)"
    if legacy:  # never rewrite the legacy file the study's weights read
        path = OUT / f"{model}_{settings.tag}.nli.npz"
    old = set_nli_settings()
    set_nli_settings(
        settings.model,
        use_question=settings.use_question,
        backend=settings.backend,
        threshold=settings.threshold,
        embedding_model=settings.embedding_model,
    )
    set_nli_cache_file(path)
    try:
        _se_common.prepare_matrices(rows)
        matrices = [_se_common.get_matrix(row) for row in rows]
    finally:
        set_nli_cache_file(None)
        set_nli_settings(
            old.model,
            use_question=old.use_question,
            backend=old.backend,
            threshold=old.threshold,
            embedding_model=old.embedding_model,
        )
    return matrices, cached_nli_seconds(path), f"computed ({path.relative_to(ROOT)})"


@dataclass
class SetupResult:
    """Scores and clusters of one setup on one LLM, and where its matrices came from."""

    tag: str
    seconds: float | None
    source: str
    scores: dict[str, np.ndarray]
    clusters: list[list[int]]


def score_setup(
    rows: list[dict], matrices: list[torch.Tensor], settings: NliSettings
) -> tuple[dict[str, np.ndarray], list[list[int]]]:
    """Every semantic score (one array per score) and the sample clusters of every question.

    SE reads the same sample likelihoods as the benchmark plugin: raw when every row has them,
    else processed (``_se_common.sample_likelihood_source``).
    """
    key = field("samples_ll_mean", _se_common.sample_likelihood_source(rows))
    scores = [
        scores_from_matrix(m, row["samples"], row.get(key), settings=settings)
        for m, row in zip(matrices, rows, strict=True)
    ]
    arrays = {name: np.array([s[name] for s in scores], dtype=float) for name in SCORES}
    return arrays, [cluster_ids(m) for m in matrices]


def compare_model(model: str, n: int) -> dict:
    """All setups on one LLM: AUROC, paired difference to the reference, agreement with it."""
    rows = load_jsonl(cache_path(model, n))
    correct = np.array([bool(row["correct"]) for row in rows])
    results: dict[str, SetupResult] = {}
    for name, settings in SETUPS.items():
        print(f"{model}: {name} ({settings.tag})")
        matrices, seconds, source = setup_matrices(model, rows, settings)
        scores, clusters = score_setup(rows, matrices, settings)
        results[name] = SetupResult(settings.tag, seconds, source, scores, clusters)
    reference = results[REFERENCE]
    report = {}
    for name, res in results.items():
        se = res.scores["semantic_entropy"]
        diff = paired_bootstrap(se, reference.scores["semantic_entropy"], correct)
        pairs = list(zip(res.clusters, reference.clusters, strict=True))
        report[name] = {
            "tag": res.tag,
            "source": res.source,
            "seconds_per_question": res.seconds,
            "auroc": {score: auroc(res.scores[score], correct) for score in SCORES},
            "se_auroc_ci": list(bootstrap_auroc(se, correct)),
            "se_vs_reference": {"diff": diff.diff, "ci_low": diff.ci_low, "ci_high": diff.ci_high},
            "spearman_se": float(spearmanr(se, reference.scores["semantic_entropy"]).statistic),
            "spearman_eigval": float(
                spearmanr(res.scores["eig_val_laplacian"], reference.scores["eig_val_laplacian"]).statistic
            ),
            "mean_ari": float(np.mean([adjusted_rand_score(a, b) for a, b in pairs])),
            "same_clusters": float(np.mean([a == b for a, b in pairs])),
            "mean_clusters": float(np.mean([len(set(c)) for c in res.clusters])),
        }
    return {
        "n": len(rows),
        "accuracy": float(correct.mean()),
        "reference": REFERENCE,
        "logprob_source": _se_common.sample_likelihood_source(rows),
        "setups": report,
    }


def verdict(low: float, high: float) -> str:
    """Bootstrap verdict of a difference: better, worse or tie (the interval contains 0)."""
    return "better" if low > 0 else "worse" if high < 0 else "tie"


def write_markdown(results: dict[str, dict], dataset: str, n: int) -> str:
    """Two tables per LLM: AUROC per setup, and agreement with the reference."""
    lines = [
        "# Semantic models",
        "",
        (
            f"Which model builds the semantic space? {dataset}-{n}, matrices from existing caches (no LLM run); "
            f"written by `scripts/compare_semantic_models.py`. Reference: {REFERENCE} (the benchmark default). "
            '"SE vs reference" is the paired bootstrap difference of SE AUROC (positive = better than the '
            "reference; tie = the 95 % interval contains 0). Spearman compares the scores per question, ARI the "
            "sample clusters per question (1 = same partition), averaged over the questions. "
            "s/question is stored with each matrix cache and was measured on the machine that built it, "
            "so it is not comparable between rows. Under embeddings the graph measures (EigVal, DegMat, Ecc) "
            "read the cosine, not the threshold, so the two mpnet rows share them; only SE, DSE, NumSets and the "
            "clusters depend on the threshold."
        ),
    ]
    for model, res in results.items():
        lines += [
            "",
            f"## {model} ({res['n']} questions, accuracy {res['accuracy']:.2f})",
            "",
            "| semantic model | " + " | ".join(SHORT[s] for s in SCORES) + " | SE vs reference | s/question |",
            "|---" * (len(SCORES) + 3) + "|",
        ]
        for name, r in res["setups"].items():
            lo, hi = r["se_auroc_ci"]
            cells = [f"{r['auroc']['semantic_entropy']:.3f} [{lo:.2f}-{hi:.2f}]"]
            cells += [f"{r['auroc'][s]:.3f}" for s in SCORES[1:]]
            d = r["se_vs_reference"]
            versus = (
                "reference"
                if name == REFERENCE
                else f"{d['diff']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] {verdict(d['ci_low'], d['ci_high'])}"
            )
            seconds = "" if r["seconds_per_question"] is None else f"{r['seconds_per_question']:.2f}"
            lines.append(f"| {name} | " + " | ".join(cells) + f" | {versus} | {seconds} |")
        lines += [
            "",
            "| semantic model | Spearman SE | Spearman EigVal | mean ARI | same clusters | mean clusters | matrices |",
            "|---|---|---|---|---|---|---|",
        ]
        for name, r in res["setups"].items():
            lines.append(
                f"| {name} | {r['spearman_se']:.3f} | {r['spearman_eigval']:.3f} | {r['mean_ari']:.3f} | "
                f"{r['same_clusters']:.0%} | {r['mean_clusters']:.2f} | {r['source']} |"
            )
    return "\n".join(lines) + "\n"


def main() -> None:
    """Compare the setups on every model and write the tables."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--models", nargs="+", default=["qwen0.5b", "qwen1.5b"])
    parser.add_argument("--n", type=int, default=200, help="questions per model (TriviaQA cache size)")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    results = {model: compare_model(model, args.n) for model in args.models}
    out_md = OUT.parent / "semantic_models.md"
    out_md.write_text(write_markdown(results, "TriviaQA", args.n))
    (OUT.parent / "semantic_models.json").write_text(json.dumps(results, indent=2) + "\n")
    print(f"wrote {out_md.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
