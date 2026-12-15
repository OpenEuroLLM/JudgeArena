"""Shared lifecycle helpers for benchmark result directories."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Generator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from itertools import count
from logging import FileHandler
from pathlib import Path
from shutil import copyfile
from typing import TYPE_CHECKING

import pandas as pd
import yaml

from judgearena.artifacts import filenames
from judgearena.artifacts.metadata import to_jsonable, write_run_metadata
from judgearena.log import attach_file_handler, get_logger, make_run_log_path
from judgearena.prompts.spec import (
    config_prompts,
    prompt_file_fields,
    serialize_run_prompts,
)
from judgearena.utils.extensions import (
    component_references,
    external_component_reference,
    python_reference,
)

if TYPE_CHECKING:
    from judgearena.config import RunConfig
    from judgearena.reports import Report

logger = get_logger(__name__)
_run_handlers: ContextVar[list[FileHandler] | None] = ContextVar(
    "run_log_handlers", default=None
)


@contextmanager
def run_logging() -> Generator[None, None, None]:
    """Detach and close this run's automatic logs when its runner exits."""
    handlers: list[FileHandler] = []
    token = _run_handlers.set(handlers)
    try:
        yield
    finally:
        _run_handlers.reset(token)
        for handler in handlers:
            get_logger().removeHandler(handler)
            handler.close()


def safe_filename(value: str) -> str:
    """Return a filesystem-safe model, task, or benchmark name."""
    slug = re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")
    return slug or "value"


def prepare_run_directory(
    cfg: RunConfig, path: str | Path, *, attach_log: bool = True
) -> Path:
    """Create a result directory and persist its resolved configuration."""
    output_dir = Path(path)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    for attempt in count():
        output_dir = Path(path) if attempt == 0 else Path(f"{path}-{attempt}")
        try:
            output_dir.mkdir()
            break
        except FileExistsError:
            continue
    if attach_log and not cfg.run.no_log_file:
        previous_handlers = get_logger().handlers.copy()
        handler = attach_file_handler(make_run_log_path(output_dir))
        run_handlers = _run_handlers.get()
        if run_handlers is not None and handler not in previous_handlers:
            run_handlers.append(handler)

    saved = cfg.model_dump(mode="json")
    if cfg.answers is not None:
        saved["answers"] = filenames.ANSWERS
    serialize_run_prompts(cfg, saved)
    from judgearena.benchmarks.scoring import _metric_type
    from judgearena.datasets.registry import dataset_adapter_type

    references = list(component_references(saved))
    references.extend((prompt, "parser") for prompt in config_prompts(saved))
    copied_components = {}
    for index, (owner, key) in enumerate(references):
        reference = python_reference(owner.get(key))
        if reference is None and key in {"adapter", "metric"}:
            resolve = dataset_adapter_type if key == "adapter" else _metric_type
            try:
                reference = python_reference(
                    external_component_reference(resolve(owner[key]))
                )
            except ValueError:
                # Data can be supplied directly; invalid metrics are reported by scoring.
                continue
        if reference is not None:
            if key == "metric" and not owner.get("name"):
                owner["name"] = owner[key]
            source, symbol = reference
            source = source.resolve()
            target = copied_components.get(source)
            if target is None:
                target = output_dir / "components" / str(index) / source.name
                target.parent.mkdir(parents=True, exist_ok=True)
                copyfile(source, target)
                copied_components[source] = target
            owner[key] = f"{target.relative_to(output_dir)}:{symbol}"
    for index, prompt in enumerate(config_prompts(saved)):
        for owner, name in prompt_file_fields(prompt):
            source = Path(owner[name])
            target = output_dir / "prompts" / str(index) / name / source.name
            target.parent.mkdir(parents=True, exist_ok=True)
            copyfile(source, target)
            owner[name] = str(target.relative_to(output_dir))
    from judgearena.tasks.registry import _canonical_sha256

    resolved = saved["resolved_task"]
    resolved["provenance"]["resolved_sha256"] = _canonical_sha256(resolved["spec"])
    (output_dir / filenames.CONFIG).write_text(
        yaml.safe_dump(saved, sort_keys=False), encoding="utf-8"
    )
    return output_dir


def write_run_metadata_safely(**kwargs):
    """Write reproducibility metadata without discarding completed results."""
    try:
        return write_run_metadata(**kwargs)
    except OSError as exc:
        logger.warning("Failed to write run metadata: %s", exc)
        return None


def write_annotation_csv(
    annotations: pd.DataFrame, folder: Path, *, prefix: str | None
) -> None:
    """Save judgments before scoring, using the run name for automatic directories."""
    name = "annotations.csv" if prefix is None else f"{prefix}-annotations.csv"
    write_annotations(annotations, folder / name)


def write_annotations(annotations: pd.DataFrame, path: str | Path) -> None:
    """Save rows, JSON-encoding nested values and heterogeneous scalar columns.

    Mixed ID columns are encoded too: json.loads restores each ID's original
    type. Uniform integer or string ID columns keep their native representation.
    """
    path = Path(path)
    if path.suffix not in (".csv", ".parquet"):
        raise ValueError("Annotations require a .csv or .parquet path.")
    frame = annotations.copy()
    json_columns = []
    for column in frame:
        if pd.api.types.infer_dtype(frame[column], skipna=True).startswith("mixed"):
            json_columns.append(column)
            frame[column] = frame[column].map(
                lambda value: (
                    None
                    if pd.api.types.is_scalar(value) and pd.isna(value)
                    else json.dumps(
                        to_jsonable(value), ensure_ascii=False, allow_nan=False
                    )
                )
            )
    if path.suffix == ".csv":
        frame.to_csv(path, index=False)
    else:
        frame.attrs["judgearena_json_columns"] = json_columns
        frame.to_parquet(path, index=False)


def read_metric_data(path: str | Path) -> pd.DataFrame:
    """Load scoring rows from the Parquet artifact named in results.json."""
    frame = pd.read_parquet(path)
    columns = frame.attrs.pop("judgearena_json_columns", None)
    if columns is None:
        # Older artifacts encoded parser results without recording column names.
        columns = frame.columns.intersection(["parsed", "parsed_a", "parsed_b"])
    for column in columns:
        frame[column] = pd.Series(
            [
                json.loads(value) if isinstance(value, str) else value
                for value in frame[column]
            ],
            index=frame.index,
            dtype=object,
        )
    return frame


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


def file_checksums(
    root: Path, *, exclude: tuple[str, ...] = (), include_logs: bool = False
) -> dict[str, str]:
    """Hash files relative to the run or release directory."""
    excluded = {root / name for name in exclude}
    return {
        str(path.relative_to(root)): file_checksum(path)
        for path in sorted(root.rglob("*"))
        if path.is_file()
        and path not in excluded
        and (include_logs or path.suffix != ".log")
    }


def finish_evaluation(
    output_dir: str | Path,
    report: Report,
    *,
    model: str | None,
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
    return report.save(
        output / filenames.RESULTS,
        model=model,
        artifacts=paths,
        files=file_checksums(
            output, exclude=(filenames.RESULTS, filenames.SUBMISSION_RECEIPT)
        ),
    )
