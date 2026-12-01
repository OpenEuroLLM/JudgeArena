"""Collect compatible saved results without changing reference ratings."""

import hashlib
import json
from collections.abc import Iterator
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import pandas as pd
import yaml
from filelock import FileLock

from judgearena.artifacts import filenames
from judgearena.artifacts.evaluation import (
    load_evaluation,
    metric_data_checksum,
    verify_files,
)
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


def _entries(collection: str | Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    """Read a collection only if every entry matches the release and bootstrap settings."""
    entries = []
    for path in sorted(Path(collection).glob("*.json")):
        entry = json.loads(path.read_text())
        if any(entry.get(key) != manifest[key] for key in ("version", "files")):
            raise ValueError("Collection contains a different release")
        _check_bootstrap(entry["bootstrap"], bootstrap_settings(manifest))
        entries.append(entry)
    return entries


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
    verify_files(submission, files)
    if filenames.EVALUATION not in files:
        raise ValueError("Submission has no evaluation manifest; replay it first")
    evaluation = load_evaluation(submission / filenames.EVALUATION)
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
    if model != evaluated_model or model in manifest.get("model_names", []):
        raise ValueError(
            "Submission model does not match its config or is a reference model"
        )
    entry = {
        "bootstrap": intervals,
        "version": manifest["version"],
        "files": manifest["files"],
        "result": result,
        "submission": str(submission.resolve()),
        "submission_files": files,
        "outcomes_sha256": outcomes_hash,
    }
    collection.mkdir(parents=True, exist_ok=True)
    target = collection / (hashlib.sha256(model.encode()).hexdigest() + ".json")
    # Check release membership and model identity together, even on the first add.
    with FileLock(collection / ".collection.lock"):
        _entries(collection, manifest)
        if target.exists():
            previous = json.loads(target.read_text())
            if (
                previous["result"]["model"] == model
                and previous["outcomes_sha256"] == outcomes_hash
                and _result_metrics(previous["result"]) == _result_metrics(result)
            ):
                return target
            raise ValueError(
                "Conflicting submission for this model: outcomes or scores differ"
            )
        with TemporaryDirectory(dir=collection) as staging:
            staged = Path(staging) / target.name
            with staged.open("w") as stream:
                json.dump(entry, stream, indent=2)
                stream.write("\n")
            staged.replace(target)
    return target


def _metric_columns(values: dict[str, Any]) -> dict[str, Any]:
    """Flatten scalar metric values into columns, leaving groups for separate rows."""
    flat = pd.json_normalize(
        {k: v for k, v in values.items() if k != "groups"}
    ).to_dict("records")[0]
    return {k: v for k, v in flat.items() if not isinstance(v, (dict, list))}


def _metric_scopes(
    metric: dict[str, Any],
) -> Iterator[tuple[dict[str, Any], dict[str, Any]]]:
    """Pair each set of metric values with its group, or an empty dict for overall."""
    yield {}, metric
    for field, groups in metric.get("groups", {}).items():
        for group in groups:
            yield {field: group["group"]}, group["values"]


def _grouped_rows(
    result: dict[str, Any],
) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """Yield one display row per metric and scope."""
    for name, metric in result["metrics"].items():
        for group, values in _metric_scopes(metric):
            columns = _metric_columns(values)
            if columns or group:
                yield (
                    next(iter(group), None),
                    {**columns, "model": result["model"], "method": name, **group},
                )


def result_rows(
    result: dict[str, Any], *, overall: bool = False, breakdown: str | None = None
) -> list[dict[str, Any]]:
    """Select overall scores or a named breakdown from a single model’s metrics."""
    return [
        row
        for field, row in _grouped_rows(result)
        if (not overall or field is None) and (breakdown is None or field == breakdown)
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

    rows = []
    available = set()
    for entry_type, result in results:
        for metric in result["metrics"].values():
            available.update(metric.get("groups", {}))
        for field, row in _grouped_rows(result):
            rows.append((field, {**row, "entry_type": entry_type}))

    # Each frozen fit reports the same reference points for a given release and scope.
    if manifest["schema_version"] >= 3:
        reference_rows = {}
        for _, result in results:
            for method, metric in result["metrics"].items():
                for group, values in _metric_scopes(metric):
                    ratings = values.get("reference_ratings")
                    if values.get("fit_mode") == "frozen" and isinstance(ratings, dict):
                        for model, rating in ratings.items():
                            key = (method, tuple(group.items()), model)
                            reference_rows[key] = (
                                next(iter(group), None),
                                dict(
                                    method=method,
                                    model=model,
                                    rating=rating,
                                    entry_type="reference",
                                    **group,
                                ),
                            )
        rows.extend(reference_rows.values())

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
            rows.append((field, {**row, "entry_type": "reference"}))

    if breakdown is not None and breakdown not in available:
        raise ValueError(
            f"Unknown breakdown: {breakdown}; available: {sorted(available)}"
        )
    fields = dict.fromkeys(key for _, row in rows for key in row)
    table = pd.DataFrame(
        [
            row
            for field, row in rows
            if (not overall and breakdown is None) or field == breakdown
        ],
        columns=list(fields),
    )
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
