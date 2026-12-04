"""Collect compatible saved results without changing reference ratings."""

import hashlib
import json
from ast import literal_eval
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import pyarrow.parquet as pq
import yaml
from filelock import FileLock

from judgearena.artifacts import filenames
from judgearena.artifacts.metadata import to_jsonable
from judgearena.artifacts.run import file_checksum, verify_files
from judgearena.leaderboard.release import (
    bootstrap_settings,
    load_manifest,
    load_release,
)


def _check_bootstrap(record: dict[str, Any], expected: dict[str, Any]) -> None:
    """Match per-method counts, including older receipts with one shared count."""
    if expected:
        counts = record.get("n_bootstraps")
        if isinstance(counts, int):
            counts = dict.fromkeys(expected["n_bootstraps"], counts)
        if (
            record.get("bootstrap_seed") != expected["bootstrap_seed"]
            or counts != expected["n_bootstraps"]
        ):
            raise ValueError(
                "Bootstrap settings differ from the release; replay the submission"
            )


def _check_collection_release(record: dict[str, Any], manifest: dict[str, Any]) -> None:
    if any(record.get(key) != manifest[key] for key in ("version", "files")):
        raise ValueError("Collection contains a different release")
    _check_bootstrap(record["bootstrap"], bootstrap_settings(manifest))


def _entries(collection: str | Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Read each model's result after checking its release identity."""
    collection = Path(collection)
    binding = collection / filenames.COLLECTION_RELEASE
    if binding.exists():
        _check_collection_release(json.loads(binding.read_text()), manifest)
    entries = []
    for path in sorted(collection.glob("*.json")):
        entry = json.loads(path.read_text())
        _check_collection_release(entry, manifest)
        entries.append(entry)
    return entries


def _write_collection_file(path: Path, payload: dict[str, Any]) -> None:
    """Expose the complete JSON file in one rename."""
    with TemporaryDirectory(dir=path.parent) as staging:
        staged = Path(staging) / path.name
        with staged.open("w") as stream:
            json.dump(payload, stream, indent=2)
            stream.write("\n")
        staged.replace(path)


def _result_metrics(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """Normalize breakdown order for comparisons between replayed submissions."""
    metrics = deepcopy(result["metrics"])
    for metric in metrics.values():
        for groups in metric.get("groups", {}).values():
            groups.sort(key=lambda group: json.dumps(group["group"], sort_keys=True))
    return metrics


def add_submission(
    release: str | Path, submission: str | Path, collection: str | Path
) -> Path:
    """Verify a submission and record one entry per model, accepting equivalent replays."""
    manifest = load_manifest(Path(release))
    submission, collection = Path(submission), Path(collection)
    receipt = json.loads((submission / filenames.SUBMISSION_RECEIPT).read_text())
    if any(receipt.get(key) != manifest[key] for key in ("version", "files")):
        raise ValueError("Submission belongs to a different release")
    intervals = bootstrap_settings(manifest)
    _check_bootstrap(receipt, intervals)
    files = receipt.get("submission_files", {})
    if not files:
        raise ValueError("Submission has no artifact checksums; replay it first")
    # Earlier submissions signed a separate manifest alongside the report.
    entry = "evaluation.json" if "evaluation.json" in files else filenames.RESULTS
    if entry not in files:
        raise ValueError("Submission has no evaluation report; replay it first")
    report_checksum = files[entry]
    verify_files(submission, {entry: report_checksum})
    evaluation = load_evaluation(submission / entry)
    if files != {**evaluation["files"], entry: report_checksum}:
        raise ValueError(
            "Submission receipt checksums differ from the evaluation report"
        )
    result = {"model": evaluation["model"], "metrics": evaluation["metrics"]}
    config_path = evaluation["artifacts"]["config"]
    outcomes_hash = metric_data_checksum(
        submission / evaluation["artifacts"]["metric_data"]
    )
    model = result["model"]
    config = yaml.safe_load((submission / config_path).read_text())
    evaluated_model = (
        config["judge"]["model"]
        if config.get("meta_eval") is not None
        else config["model"]["name"]
    )
    if model != evaluated_model or model in manifest["opponent_models"]:
        raise ValueError(
            "Submission model does not match its config or is a reference model"
        )
    identity = {
        "version": manifest["version"],
        "files": manifest["files"],
        "bootstrap": intervals,
    }
    entry = {
        **identity,
        "result": result,
        "submission": str(submission.resolve()),
        "submission_files": files,
        "outcomes_sha256": outcomes_hash,
    }
    collection.mkdir(parents=True, exist_ok=True)
    target = collection / (hashlib.sha256(model.encode()).hexdigest() + ".json")
    binding = collection / filenames.COLLECTION_RELEASE
    with FileLock(collection / ".collection.lock"):
        bound = binding.exists()
        if bound:
            _check_collection_release(json.loads(binding.read_text()), manifest)
        else:
            # Check all entries once when adopting an older collection.
            _entries(collection, manifest)
        if target.exists():
            previous = json.loads(target.read_text())
            _check_collection_release(previous, manifest)
            if (
                previous["result"]["model"] != model
                or previous["outcomes_sha256"] != outcomes_hash
                or _result_metrics(previous["result"]) != _result_metrics(result)
            ):
                raise ValueError(
                    "Conflicting submission for this model: outcomes or scores differ"
                )
        else:
            _write_collection_file(target, entry)
        if not bound:
            _write_collection_file(binding, identity)
    return target


def _metric_columns(values: dict[str, Any]) -> dict[str, Any]:
    """Flatten scalar metric values into columns, leaving groups for separate rows."""
    flat = pd.json_normalize(
        {k: v for k, v in values.items() if k not in {"groups", "breakdown_errors"}}
    ).to_dict("records")[0]
    return {k: v for k, v in flat.items() if not isinstance(v, (dict, list))}


def _metric_scopes(
    metric: dict[str, Any], declared: tuple[str, ...] = ()
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair metric values or errors with their group. An empty dict means overall."""
    yield {}, metric
    groups = metric.get("groups", {})
    for field, entries in groups.items():
        for group in entries:
            yield {field: group["group"]}, group["values"]
    errors = metric.get("breakdown_errors", {})
    for scope, error in errors.items():
        if scope in declared or scope in groups or "=" not in scope:
            yield {scope: None}, {"error": error}
        else:
            # Scoring records a failed group as field=repr(value).
            field, _, value = scope.partition("=")
            try:
                value = literal_eval(value)
            except (ValueError, SyntaxError):
                pass
            yield {field: value}, {"error": error}
    if "error" in metric:
        for field in declared:
            if field not in groups and field not in errors:
                yield {field: None}, {"error": metric["error"]}


def _add_group_columns(
    rows: list[tuple[dict[str, Any], dict[str, Any]]], fields: set[str]
) -> dict[str, str]:
    """Name group columns once per table so a group never overwrites a score or identity."""
    occupied = {"model", "method", "entry_type"}
    occupied.update(key for _, values in rows for key in values)
    labels = {field: field for field in fields - occupied}
    for field in sorted(fields & occupied):
        label = "group." + field
        while label in occupied or label in labels.values():
            label = "group." + label
        labels[field] = label
    for group, values in rows:
        values.update((labels[field], value) for field, value in group.items())
    return labels


def _model_rows(
    result: dict[str, Any],
    declared: dict[str, tuple[str, ...]],
    *,
    entry_type: str | None = None,
    include_references: bool = False,
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Yield a model’s metric results and, when requested, its frozen reference ratings."""
    for name, metric in result["metrics"].items():
        for group, values in _metric_scopes(metric, declared.get(name, ())):
            columns = _metric_columns(values)
            if columns or group:
                row = {**columns, "model": result["model"], "method": name}
                if entry_type is not None:
                    row["entry_type"] = entry_type
                yield group, row
            ratings = values.get("reference_ratings")
            if (
                include_references
                and values.get("fit_mode") == "frozen"
                and isinstance(ratings, dict)
            ):
                for model, rating in ratings.items():
                    yield (
                        group,
                        dict(
                            method=name,
                            model=model,
                            rating=rating,
                            entry_type="reference",
                        ),
                    )


def result_rows(
    result: dict[str, Any], *, overall: bool = False, breakdown: str | None = None
) -> list[dict[str, Any]]:
    """Select overall scores or a named breakdown from a single model’s metrics."""
    rows = list(_model_rows(result, {}))
    _add_group_columns(rows, {field for group, _ in rows for field in group})
    return [
        row
        for group, row in rows
        if (not overall or not group) and (breakdown is None or breakdown in group)
    ]


def submission_table(
    release: str | Path,
    collection: str | Path,
    *,
    columns: list[str] | None = None,
    sort_by: str | None = None,
    ascending: bool = True,
    overall: bool = False,
    breakdown: str | None = None,
) -> pd.DataFrame:
    """Combine submissions, observed reference metrics, and frozen reference ratings.

    Each row describes one model and method, either overall or for a single
    breakdown value. Selecting a breakdown keeps its column in the result.
    """
    manifest, references = load_release(Path(release))
    if overall and breakdown is not None:
        raise ValueError("Select overall or a breakdown, not both")
    entries = _entries(collection, manifest)
    results = [("submission", entry["result"]) for entry in entries]
    if filenames.RESULTS in manifest["files"]:
        observed = json.loads((Path(release) / filenames.RESULTS).read_text())
        for model, metrics in observed.get("observed_reference_metrics", {}).items():
            results.append(
                ("historical_reference", {"model": model, "metrics": metrics})
            )

    declared = {
        spec.get("name") or spec["metric"]: tuple(spec.get("breakdown_by", ()))
        for spec in manifest.get("metrics", [])
    }
    available = {field for fields in declared.values() for field in fields}
    rows = []
    seen_references = set()
    for entry_type, result in results:
        for metric in result["metrics"].values():
            available.update(metric.get("groups", {}))
        for group, row in _model_rows(
            result,
            declared,
            entry_type=entry_type,
            include_references=manifest["schema_version"] != 2,
        ):
            if row["entry_type"] == "reference":
                key = (row["method"], row["model"], tuple(group.items()))
                if key in seen_references:
                    continue
                seen_references.add(key)
            rows.append((group, row))

    for method in manifest.get("rating_metrics", []):
        fields = method.get("breakdown_by")
        if fields is None:
            # Older releases fitted references in a single group, usually language.
            field = manifest.get("group_by", "lang")
            fields = [field] if field else []
        available.update(fields)
        for row in references.loc[references.method == method["name"]].to_dict(
            "records"
        ):
            field = next((key for key in fields if pd.notna(row[key])), None)
            group = {field: row[field]} if field is not None else {}
            for column in fields:
                row.pop(column, None)
            rows.append((group, {**row, "entry_type": "reference"}))

    available.update(field for group, _ in rows for field in group)
    if breakdown is not None and breakdown not in available:
        raise ValueError(
            f"Unknown breakdown: {breakdown}; available: {sorted(available)}"
        )
    labels = _add_group_columns(rows, available)
    fields = dict.fromkeys(key for _, row in rows for key in row)
    table = pd.DataFrame(
        [
            row
            for group, row in rows
            if (not overall or not group) and (breakdown is None or breakdown in group)
        ],
        columns=list(fields),
    )
    breakdown = labels[breakdown] if breakdown is not None else None
    if breakdown is not None and breakdown not in table:
        table[breakdown] = pd.Series(dtype=object)
    order = [
        column
        for column in (breakdown, "method", "model")
        if column is not None and column in table
    ]
    if sort_by is not None:
        if sort_by not in table:
            raise ValueError(f"Unknown table column: {sort_by}")
        table = table.sort_values(sort_by, ascending=ascending, kind="stable")
    elif order:
        table = table.sort_values(order, kind="stable")
    leading = [
        column
        for column in (breakdown, "method", "entry_type", "model")
        if column is not None and column in table
    ]
    if columns is None:
        columns = leading + [column for column in table if column not in leading]
    if breakdown is not None and breakdown not in columns:
        columns = [breakdown, *columns]
    unknown = set(columns) - set(table.columns)
    if unknown:
        raise ValueError(f"Unknown table columns: {sorted(unknown)}")
    return table.loc[:, columns].reset_index(drop=True)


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
