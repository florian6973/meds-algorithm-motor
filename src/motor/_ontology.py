# Ported from florian6973/meds-model-motor-ft@9c250136eb4caeff233152b43fa09a41a2c5bd4e src/motor_ft/ontology.py
# (originally written for the MOTOR-FT port; flat replacement for ORA prepare.py's Athena ontology).
# Changes for meds-algorithm-motor: ORA imports point at the vendored motor._ora; module renamed and
# old-contract command/manifest plumbing removed (meds-algorithm core owns staging and manifests).
# Licensed under this package's MIT license.
"""Ontology construction for MOTOR-FT.

``prepare.py`` builds ``motor._ora.ontology.Ontology(athena_path, code_metadata_path)`` and then
``prune_to_dataset(...)``, which requires an OHDSI Athena download: three CSVs behind a free account
and a manual licence click. That is an operator action, not something a job script can fetch, and
the operator directed this port to run without it.

Running without Athena does not require patching the library. ``Ontology.get_all_parents`` returns
``{code}`` for any code absent from ``parents_map``, so an Ontology with an empty ``parents_map``
makes the hierarchical tokenizer degenerate to a flat one and every downstream call site --
``HierarchicalTokenizer.train``, ``MOTOR_SurvivalCalculator``, ``get_feature_codes`` -- keeps
working unchanged. What is built here is a genuine ``motor._ora.ontology.Ontology`` instance rather than a
look-alike, so the pickle the library later loads is the class it expects.
"""

from __future__ import annotations

import collections
from pathlib import Path
from typing import Any

SUPPORTED = ("flat",)


def build_ontology(kind: str, *, code_metadata_path: Path | str, athena_path: Path | str | None = None):
    """Return an ``motor._ora.ontology.Ontology`` and a description of what it contains."""
    if kind != "flat":
        raise ValueError(
            f"ontology={kind!r} is not implemented in this port; supported values are {list(SUPPORTED)}. "
            "The OMOP hierarchy needs an Athena download (operator action) and was closed by decision "
            "for this implementation; see IMPLEMENTATION_REPORT.md."
        )
    if athena_path is not None:
        raise ValueError("athena_path is not accepted by this port; ontology=flat takes no Athena input")
    import motor._ora.ontology

    ontology = motor._ora.ontology.Ontology.__new__(motor._ora.ontology.Ontology)
    ontology.description_map = {}
    ontology.parents_map = collections.defaultdict(set)
    ontology.children_map = collections.defaultdict(set)
    ontology.all_parents_map = {}
    ontology.all_children_map = {}

    summary = flat_ontology_summary(code_metadata_path)
    return ontology, summary


def flat_ontology_summary(code_metadata_path: Path | str) -> dict[str, Any]:
    """Describe the hierarchy that running flat declines to use.

    The parent vocabularies are counted here rather than asserted from the issue thread, so the
    number travels with the artifact and can be checked against whichever extract was actually read.
    """
    from ._data import code_metadata_summary

    summary = dict(code_metadata_summary(code_metadata_path))
    summary["kind"] = "flat"
    summary["parents_used"] = 0
    summary["athena"] = None
    summary["note"] = (
        "parents_map is empty, so get_all_parents(code) == {code} and the hierarchical tokenizer "
        "degenerates to a flat vocabulary"
    )
    return summary
