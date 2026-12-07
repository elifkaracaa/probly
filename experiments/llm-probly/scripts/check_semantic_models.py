"""Run the semantic model checks and record them for the support levels.

The semantic methods reach support level 2 only if the semantic model behind their matrices
passed the checks of ``common/semantic_checks.py`` (label mapping and three probe pairs for an
NLI model; finite, unit-length embeddings that rank a paraphrase above an unrelated text for an
embedder). The benchmark runs these checks whenever it loads a model, but a run that finds every
matrix in its cache never loads one. This script loads each semantic setup once, runs the checks
and writes the outcome with ``common.support.record_semantic_probe`` to
``results/validation/semantic_models.json``, where ``cli support`` reads it
(``semantic_probe:<tag>``, the tag being the ``"nli"`` field of the score records).

Run from ``experiments/llm-probly``::

    uv run python -m cli check-semantic                    # every setup of the semantic model comparison
    uv run python -m cli check-semantic --setups deberta-large "mpnet @ 0.9"

A setup that fails is recorded as failed (with the reason printed), and the script exits with
status 1 after checking the others.
"""

from __future__ import annotations

import argparse
from typing import TYPE_CHECKING

from common.nli_matrix import set_nli_settings
from common.semantic_checks import SemanticModelError, check_semantic_model
from common.support import record_semantic_probe
from methods import _se_common
from scripts.compare_semantic_models import SETUPS

if TYPE_CHECKING:
    from collections.abc import Sequence

    from common.nli_matrix import NliSettings

SOURCE = "scripts/check_semantic_models.py (common/semantic_checks.py)"


def check_setup(settings: NliSettings) -> str | None:
    """Load the setup's semantic model and run its checks; the failure message, or None if it passed."""
    old = set_nli_settings()
    set_nli_settings(
        settings.model,
        use_question=settings.use_question,
        backend=settings.backend,
        threshold=settings.threshold,
        embedding_model=settings.embedding_model,
    )
    try:
        clusterer = _se_common.get_clusterer()  # checks a model the first time it is loaded
        check_semantic_model(clusterer, settings.hf_name)  # and again here, also for a cached model
    except SemanticModelError as error:
        return str(error)
    finally:
        set_nli_settings(
            old.model,
            use_question=old.use_question,
            backend=old.backend,
            threshold=old.threshold,
            embedding_model=old.embedding_model,
        )
    return None


def main(argv: Sequence[str] | None = None) -> None:
    """Check every chosen setup and record the outcomes.

    Raises:
        SystemExit: With status 1 if any setup failed (after all of them were checked and recorded).
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS), help="setups to check (default: all)"
    )
    args = parser.parse_args(argv)
    failed = 0
    for name in args.setups:
        settings = SETUPS[name]
        problem = check_setup(settings)
        path = record_semantic_probe(settings.tag, passed=problem is None, source=SOURCE)
        print(f"{name} ({settings.tag}): {'passed' if problem is None else 'FAILED: ' + problem}")
        failed += problem is not None
    print(f"recorded in {path.as_posix()}")
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
