"""Shared fail-closed protection for candidate and evaluation outputs.

Offline experiments must never turn an output-path typo into a mutation of
the live bank, a preserved baseline, or a frozen evaluation corpus.  This
module centralizes that contract so builders and evaluators do not each carry
slightly different path checks.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

from hdc_det import paths


# These are preserved reference artifacts in this repository.  Exact paths
# are protected even if a caller explicitly enables overwrite.  Frozen corpus
# trees are discovered from their freeze.json marker rather than listed here.
KNOWN_IMMUTABLE_RELATIVE_PATHS = (
    Path("data/bank_v1.npz"),
    Path("data/bank_shahed136_clean.npz"),
    Path("data/bank_shahed136_clean.manifest.csv"),
    Path("data/bank_shahed136_train_enriched.npz"),
    Path("data/bank_shahed136_train_enriched.manifest.csv"),
)


class OutputSafetyError(ValueError):
    """Raised before a requested output could mutate protected evidence."""


def _resolved(path: os.PathLike[str] | str) -> Path:
    return Path(path).expanduser().resolve()


def _contains(parent: Path, child: Path) -> bool:
    """Return whether ``parent`` is ``child`` or one of its ancestors."""

    return parent == child or parent in child.parents


def known_immutable_artifacts(
    *, repository_root: os.PathLike[str] | str | None = None
) -> tuple[Path, ...]:
    """Return dynamic live-bank and repository baseline protection paths."""

    root = _resolved(paths.ROOT if repository_root is None else repository_root)
    live = _resolved(paths.BANK_PATH)
    # The default bank stays protected even when HDC_BANK selects another
    # live bank, so switching cannot disarm the shipped-bank write guard.
    default_live = _resolved(paths.DEFAULT_BANK_PATH)
    baselines = tuple(
        (root / relative).resolve()
        for relative in KNOWN_IMMUTABLE_RELATIVE_PATHS
    )
    # Preserve order while removing possible duplicates.
    return tuple(dict.fromkeys((live, default_live, *baselines)))


def assert_safe_output_path(
    path: os.PathLike[str] | str,
    *,
    role: str = "output",
    repository_root: os.PathLike[str] | str | None = None,
    protected_artifacts: Iterable[os.PathLike[str] | str] = (),
) -> Path:
    """Resolve and validate one output path under the shared safety contract.

    The check rejects:

    * the live bank and known immutable baseline artifacts;
    * caller-supplied protected input artifacts;
    * a path equal to or below any directory marked by ``freeze.json``; and
    * an existing output directory containing a frozen corpus at any depth.

    Protecting ancestors of immutable artifacts also prevents a directory
    replacement from deleting a protected file nested below it.
    """

    output = _resolved(path)
    live = _resolved(paths.BANK_PATH)
    known = known_immutable_artifacts(repository_root=repository_root)
    additional = tuple(_resolved(item) for item in protected_artifacts)
    for protected in (*known, *additional):
        if _contains(output, protected) or _contains(protected, output):
            if protected == live:
                raise OutputSafetyError(
                    f"{role} refuses to write the live bank: {output}"
                )
            raise OutputSafetyError(
                f"{role} refuses protected immutable artifact {protected}: "
                f"{output}"
            )

    for candidate in (output, *output.parents):
        marker = candidate / "freeze.json"
        if marker.is_file():
            raise OutputSafetyError(
                f"{role} refuses output {output} below frozen corpus marker "
                f"{marker}"
            )

    if output.is_dir():
        marker = next(output.rglob("freeze.json"), None)
        if marker is not None and marker.is_file():
            raise OutputSafetyError(
                f"{role} refuses output directory {output} containing nested "
                f"frozen corpus marker {marker}"
            )
    return output


def assert_safe_output_paths(
    outputs: Iterable[os.PathLike[str] | str],
    *,
    role: str = "output",
    repository_root: os.PathLike[str] | str | None = None,
    protected_artifacts: Iterable[os.PathLike[str] | str] = (),
) -> tuple[Path, ...]:
    """Validate a distinct collection of outputs and return resolved paths."""

    resolved = tuple(_resolved(path) for path in outputs)
    if len(resolved) != len(set(resolved)):
        raise OutputSafetyError(f"{role} paths must be distinct")
    protected = tuple(protected_artifacts)
    return tuple(
        assert_safe_output_path(
            path,
            role=role,
            repository_root=repository_root,
            protected_artifacts=protected,
        )
        for path in resolved
    )


__all__ = [
    "KNOWN_IMMUTABLE_RELATIVE_PATHS",
    "OutputSafetyError",
    "assert_safe_output_path",
    "assert_safe_output_paths",
    "known_immutable_artifacts",
]
