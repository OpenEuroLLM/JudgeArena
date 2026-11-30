"""Write and verify immutable leaderboard releases."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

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


def bootstrap_settings(manifest):
    methods = manifest["rating_metrics"]
    if not methods:
        return {}
    return {
        "bootstrap_seed": manifest["bootstrap_seed"],
        "n_bootstraps": {method["name"]: method["n_bootstraps"] for method in methods},
    }


def load_manifest(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["schema_version"] != 2:
        raise ValueError("Unsupported leaderboard schema version")
    verify_files(path, manifest["files"])
    return manifest


def load_release(path):
    manifest = load_manifest(path)
    return manifest, read_reference_ratings(Path(path), manifest)


@contextmanager
def release_directory(destination):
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


def write_manifest(cfg, output, **metadata):
    prepare_run_directory(cfg, output / "execution", attach_log=False)
    manifest = dict(
        schema_version=2,
        **metadata,
        metrics=[
            m.model_dump(mode="json")
            for m in cfg.resolved_task.spec.protocol.scoring.metrics
        ],
        files={
            str(p.relative_to(output)): checksum(p)
            for p in sorted(output.rglob("*"))
            if p.is_file()
        },
    )
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def prepare_release(cfg, settings, output, *, candidate: Path | None = None, data=None):
    """Publish the task inputs, optionally importing a curated panel from the candidate directory."""
    options = settings.model_dump(exclude={"version"}, exclude_unset=True)
    with release_directory(output) as stage:
        if candidate is None:
            adapter = resolve_benchmark(cfg.resolved_task).adapter
            cfg, metadata = adapter.prepare_inputs(cfg, stage, data=data, **options)
        else:
            if settings.max_reference_comparisons is not None:
                raise ValueError(
                    "max_reference_comparisons requires task-provided recorded battles"
                )
            cfg, metadata = import_recorded_panel(
                cfg, candidate, stage, labels=options.get("labels")
            )
        return write_manifest(cfg, stage, version=settings.version, **metadata)


def create_release(cfg, battles, panel, output, *, version, **options):
    """Publish a recorded panel curated outside JudgeArena."""
    if not version:
        raise ValueError("A release requires a version")
    preparation = options.pop("preparation", None)
    with release_directory(output) as stage:
        cfg, metadata = write_recorded_inputs(cfg, battles, panel, stage, **options)
        return write_manifest(
            cfg, stage, version=version, preparation=preparation, **metadata
        )


def release_inputs(release, manifest, ratings, model_outputs=None):
    """Load a published panel for Python callers inspecting prepared answers."""
    if manifest["input"] == "meta_eval":
        return read_meta_inputs(release, manifest, model_outputs=model_outputs)
    return read_answer_inputs(
        release, manifest, model_outputs=model_outputs, ratings=ratings
    )
