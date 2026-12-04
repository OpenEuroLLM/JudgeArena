"""Portable results and artifacts shared by evaluation runners."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pyarrow.parquet as pq

from judgearena.artifacts import filenames
from judgearena.artifacts.metadata import to_jsonable

if TYPE_CHECKING:
    from judgearena.reports import (
        AnnotationReport,
        BattleReport,
        ComparisonReport,
        MetaEvalReport,
    )


def file_checksum(path: str | Path) -> str:
    """Detect byte-level changes to a saved artifact."""
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def verify_files(root: str | Path, files: Mapping[str, str]) -> None:
    """Verify file contents and require every path to stay inside the artifact folder."""
    root = Path(root).resolve()
    for name, expected in files.items():
        path = (root / name).resolve()
        if (
            not path.is_relative_to(root)
            or not path.is_file()
            or file_checksum(path) != expected
        ):
            raise ValueError(f"Artifact checksum mismatch: {name}")


def metric_data_checksum(path: str | Path) -> str:
    """Identify equivalent scoring rows despite Parquet encoding or column order.

    Row order remains significant; this identifies replayed data, not shuffled data.
    """
    path = Path(path)
    if path.suffix != ".parquet":
        return file_checksum(path)
    table = pq.read_table(path)
    table = table.select(sorted(table.column_names))
    # Native values retain float precision and nested data across Parquet encodings.
    payload = {"columns": table.column_names, "rows": table.to_pylist()}
    return hashlib.sha256(
        json.dumps(to_jsonable(payload), sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def finish_evaluation(
    output_dir: str | Path,
    report: AnnotationReport | BattleReport | ComparisonReport | MetaEvalReport,
    *,
    model: str,
    artifacts: Mapping[str, str | Path],
) -> Path:
    """Write results.json so consumers need not know each runner's filenames.

    Call after saving the run's artifacts; checksums capture their final contents.
    """
    output = Path(output_dir).resolve()
    paths = {"config": output / filenames.CONFIG, **artifacts}
    if "metric_data" not in paths:
        raise ValueError("Evaluation requires a metric_data artifact")
    # Relative paths keep the manifest usable when the run directory is copied.
    paths = {
        role: str(Path(path).resolve().relative_to(output))
        for role, path in paths.items()
    }
    payload = {
        **report.to_dict(),
        "model": model,
        "artifacts": paths,
        # Include replay dependencies too, but exclude manifests and changing logs.
        "files": {
            str(path.relative_to(output)): file_checksum(path)
            for path in sorted(output.rglob("*"))
            if path.is_file()
            and path
            not in {
                output / filenames.RESULTS,
                output / filenames.SUBMISSION_RECEIPT,
            }
            and path.suffix != ".log"
        },
    }
    target = output / filenames.RESULTS
    target.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n")
    return target


def load_evaluation(path: str | Path) -> dict[str, Any]:
    """Read a result only after validating its declared artifacts."""
    path = Path(path)
    output = path.parent.resolve()
    result = json.loads(path.read_text())
    artifacts, files = result.get("artifacts", {}), result.get("files", {})
    legacy = path.name == "evaluation.json"
    if (
        result.get("schema_version") != (1 if legacy else "2")
        or not {"config", "metric_data"} <= artifacts.keys()
        or not {"metrics", "model"} <= result.keys()
        or (legacy and "report" not in artifacts)
    ):
        raise ValueError("Evaluation has no complete artifact manifest")
    if not set(artifacts.values()) <= files.keys():
        raise ValueError("Evaluation artifacts are missing checksums")
    verify_files(output, files)
    if legacy:
        report = json.loads((output / artifacts["report"]).read_text())
        if report.get("metrics") != result.get("metrics"):
            raise ValueError("Evaluation metrics do not match its report")
    return result
