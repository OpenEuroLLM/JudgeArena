"""Write and verify immutable leaderboard releases."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TYPE_CHECKING, Any

from judgearena.artifacts import filenames
from judgearena.artifacts.evaluation import file_checksum as checksum
from judgearena.artifacts.evaluation import verify_files
from judgearena.artifacts.prepared import (
    import_recorded_panel,
    read_answer_inputs,
    write_recorded_inputs,
)
from judgearena.artifacts.run import prepare_run_directory
from judgearena.benchmarks.elo.references import read_reference_ratings
from judgearena.benchmarks.meta_eval.runner import read_meta_inputs
from judgearena.benchmarks.registry import resolve_benchmark

if TYPE_CHECKING:
    import pandas as pd

    from judgearena.config import RunConfig
    from judgearena.datasets.data import CompletionData
    from judgearena.leaderboard.settings import LeaderboardSettings


def bootstrap_settings(manifest: dict[str, Any]) -> dict[str, Any]:
    """Return the common seed and per-method replicate counts for frozen ratings."""
    methods = manifest.get("rating_metrics", [])
    if not methods:
        return {}
    return {
        "bootstrap_seed": manifest["bootstrap_seed"],
        "n_bootstraps": {method["name"]: method["n_bootstraps"] for method in methods},
    }


def load_manifest(path: str | Path) -> dict[str, Any]:
    """Load the release declaration after verifying all files listed in its manifest."""
    path = Path(path)
    manifest = json.loads((path / filenames.RELEASE_MANIFEST).read_text())
    if manifest["schema_version"] not in (2, 3):
        raise ValueError("Unsupported leaderboard schema version")
    verify_files(path, manifest["files"])
    return manifest


def load_release(path: str | Path) -> tuple[dict[str, Any], pd.DataFrame]:
    """Return the verified manifest and its reference ratings, if any."""
    manifest = load_manifest(path)
    return manifest, read_reference_ratings(Path(path), manifest)


@contextmanager
def release_directory(destination: str | Path) -> Iterator[Path]:
    """Stage files beside the destination and publish the directory on successful exit."""
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    # Publish only complete releases; failed builds leave reusable inference caches.
    with TemporaryDirectory(
        prefix=f".{destination.name}-", dir=destination.parent
    ) as staging:
        output = Path(staging) / "release"
        output.mkdir()
        yield output
        output.rename(destination)


def write_manifest(cfg: RunConfig, output: Path, **metadata: Any) -> dict[str, Any]:
    """Save the execution config and record checksums relative to the release root."""
    cfg = cfg.model_copy(update={"protocol": cfg.resolved_protocol})
    prepare_run_directory(cfg, output / filenames.EXECUTION_DIR, attach_log=False)
    manifest = dict(
        schema_version=3,
        **metadata,
        metrics=[
            m.model_dump(mode="json") for m in cfg.resolved_protocol.scoring.metrics
        ],
        files={
            str(p.relative_to(output)): checksum(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    (output / filenames.RELEASE_MANIFEST).write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    return manifest


def require_evaluation_stage(stage: str) -> None:
    """A submission can generate answers once the release exists."""
    if stage != "evaluate":
        raise ValueError(
            "Use leaderboard evaluate --stage generate for generation-only runs"
        )


def prepare_release(
    cfg: RunConfig,
    settings: LeaderboardSettings,
    output: str | Path,
    *,
    candidate: Path | None = None,
    data: CompletionData | None = None,
) -> dict[str, Any]:
    """Publish the task inputs, optionally importing a curated panel from the candidate directory."""
    require_evaluation_stage(cfg.stage)
    options = settings.model_dump(exclude={"version"}, exclude_unset=True)
    with release_directory(output) as stage:
        if candidate is None:
            assert cfg.resolved_task is not None
            adapter = resolve_benchmark(cfg.resolved_task).adapter
            cfg, metadata = adapter.prepare_inputs(cfg, stage, data=data, **options)
        else:
            if settings.max_reference_comparisons is not None:
                raise ValueError(
                    "max_reference_comparisons requires task-provided recorded battles"
                )
            cfg, metadata = import_recorded_panel(cfg, candidate, stage)
        return write_manifest(cfg, stage, version=settings.version, **metadata)


def create_release(
    cfg: RunConfig,
    battles: pd.DataFrame,
    panel: pd.DataFrame,
    output: str | Path,
    *,
    version: str,
    **options: Any,
) -> dict[str, Any]:
    """Publish a recorded panel curated outside JudgeArena."""
    require_evaluation_stage(cfg.stage)
    if not version:
        raise ValueError("A release requires a version")
    preparation = options.pop("preparation", None)
    with release_directory(output) as stage:
        cfg, metadata = write_recorded_inputs(cfg, battles, panel, stage, **options)
        return write_manifest(
            cfg, stage, version=version, preparation=preparation, **metadata
        )


def release_inputs(
    release: str | Path,
    manifest: dict[str, Any],
    ratings: pd.DataFrame,
    model_outputs: pd.DataFrame | None = None,
) -> tuple[CompletionData | None, dict[str, Any]]:
    """Return frozen task data and runner options. Meta-evaluation carries its battles in the options."""
    if manifest["input"] == "meta_eval":
        return read_meta_inputs(release, manifest, model_outputs=model_outputs)
    return read_answer_inputs(
        release, manifest, model_outputs=model_outputs, ratings=ratings
    )
