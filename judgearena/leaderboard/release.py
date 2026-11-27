"""Write and verify immutable leaderboard releases."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from judgearena.artifacts import to_jsonable
from judgearena.artifacts.evaluation import file_checksum as checksum
from judgearena.artifacts.evaluation import verify_files
from judgearena.artifacts.run import prepare_run_directory, write_annotations
from judgearena.battles import hard_preferences, has_support, preference_values
from judgearena.benchmarks.elo.rating import fit_reference_ratings
from judgearena.benchmarks.meta_eval.annotate import prepare_reference_comparisons
from judgearena.benchmarks.pairwise.graph import validate_graph_task
from judgearena.benchmarks.pairwise.judging import (
    judge_configured_comparisons as judge_comparisons,
)
from judgearena.datasets.data import restore_nested_columns
from judgearena.leaderboard.prepare import (
    battle_groups,
    reference_intervals,
    reference_pool,
)
from judgearena.leaderboard.scoring import score_metrics
from judgearena.leaderboard.settings import configured_metrics


def bootstrap_settings(manifest):
    methods = manifest["rating_metrics"]
    if not methods:
        return {}
    return {
        "bootstrap_seed": manifest["bootstrap_seed"],
        "n_bootstraps": {method["name"]: method["n_bootstraps"] for method in methods},
    }


def load_release(path):
    path = Path(path)
    manifest = json.loads((path / "manifest.json").read_text())
    if manifest["schema_version"] != 2:
        raise ValueError("Unsupported leaderboard schema version")
    verify_files(path, manifest["files"])
    if "ratings.parquet" in manifest["files"]:
        return manifest, pd.read_parquet(path / "ratings.parquet")
    group_by = manifest.get("group_by")
    converters = {}
    if group_by:
        # CSV inference would turn a category such as "01" into the number 1.
        values = {str(value): value for value in manifest["groups"]}
        converters[group_by] = values.__getitem__
    ratings = (
        pd.read_csv(path / "ratings.csv", converters=converters)
        if "ratings.csv" in manifest["files"]
        else pd.DataFrame(columns=["method", "model", "rating"])
    )
    return manifest, ratings


@contextmanager
def release_directory(cfg, destination):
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
        prepare_run_directory(cfg, output / "execution", attach_log=False)
        yield output
        output.rename(destination)


def write_manifest(cfg, output, **metadata):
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


def create_completion_release(cfg, data, output, *, version, metrics=None):
    """Freeze selected instructions and, for pairwise runs, baseline answers."""
    from judgearena.benchmarks.pairwise.baselines import resolve_baseline_plan
    from judgearena.benchmarks.pairwise.comparisons import (
        preload_model_outputs,
        prepare_answers,
        select_instructions,
    )

    ratings, _ = configured_metrics(cfg) if metrics is None else metrics
    if ratings:
        raise ValueError(
            "Frozen ratings require a reference graph, not baseline answers"
        )
    runner = cfg.resolved_task.spec.protocol.runner
    if runner not in {"pairwise", "single_answer"}:
        raise ValueError("Completion releases require a pairwise or single_answer task")
    instructions = select_instructions(cfg, data.instructions)
    if instructions.empty:
        raise ValueError("A release requires at least one instruction")
    plan = None
    if runner == "single_answer":
        from judgearena.benchmarks.evaluation import prepare_independent_judge

        prepare_independent_judge(cfg, data, instructions)
    else:
        plan = resolve_baseline_plan(
            task_id=cfg.task,
            task=cfg.resolved_task,
            runtime_baseline=cfg.model.baseline,
            instructions=instructions,
        )
        data = preload_model_outputs(data, plan.unique_models)
    with release_directory(cfg, output) as stage:
        instructions.to_parquet(stage / "instructions.parquet")
        if plan is not None:
            outputs = []
            for model in plan.unique_models:
                ids = plan.baseline_by_index.index[plan.baseline_by_index == model]
                answers = prepare_answers(
                    cfg, data, instructions.loc[ids], model, role="B"
                )
                if answers.completion.isna().any():
                    raise ValueError(f"Missing baseline answers for {model}")
                outputs.append(answers.rename_axis("instruction_index").reset_index())
            pd.concat(outputs, ignore_index=True).to_parquet(
                stage / "model_outputs.parquet", index=False
            )
            plan.baseline_by_index.rename("model").rename_axis(
                "instruction_index"
            ).reset_index().to_parquet(stage / "baselines.parquet", index=False)
        (stage / "results.json").write_text("{}\n")
        return write_manifest(
            cfg,
            stage,
            version=version,
            input="baseline" if plan is not None else "independent",
            labels="judge",
            model_names=plan.unique_models if plan is not None else [],
            rating_metrics=[],
        )


def validate_release_inputs(battles, panel, *, version, labels):
    if labels not in {"human", "judge"}:
        raise ValueError("labels must be human or judge")
    if not version or battles.empty or panel.empty:
        raise ValueError("A release requires a version, reference battles and a panel")
    required = {
        "battle_id",
        "instruction",
        "model_a",
        "model_b",
        "completion_a",
        "completion_b",
    }
    for name, frame in (("references", battles), ("panel", panel)):
        missing = required - set(frame)
        if missing or frame[list(required)].isna().any().any():
            raise ValueError(f"Invalid {name} columns: {sorted(missing)}")
        if frame.battle_id.duplicated().any():
            raise ValueError(f"Duplicate battle IDs in {name}")
    if not panel.opponent_slot.isin(["a", "b"]).all():
        raise ValueError("Panel opponent_slot must be a or b")
    for row in panel.itertuples():
        if row.opponent_model != getattr(row, f"model_{row.opponent_slot}"):
            raise ValueError("Panel opponent does not match its selected slot")
    if labels == "human" and (
        "reference_pref" not in battles or battles.reference_pref.isna().any()
    ):
        raise ValueError("Human releases require reference_pref on every battle")


def reference_rating_table(outcomes, configured, *, seed, group_by=None):
    """Rate every reference model for each group and method, with grouped intervals."""
    records = []
    for group, frame in battle_groups(outcomes, group_by):
        expected_models = set(frame.model_a) | set(frame.model_b)
        frame = frame.dropna(subset=["pref"])
        names = set(frame.model_a) | set(frame.model_b)
        if frame.empty or names != expected_models:
            raise ValueError(
                f"{group}: insufficient valid judgments for reference models"
            )
        for method, metric in configured:
            baseline = metric.baseline_model
            bootstraps = metric.n_bootstraps
            scoring = frame.assign(
                reference_pref=frame.pref
                if metric.soft
                else hard_preferences(frame.pref)
            )
            if (
                metric.reference_min_battles
                and not has_support(scoring, metric.reference_min_battles).all()
            ):
                raise ValueError(
                    f"{group}/{method}: reference models must each have at least "
                    f"{metric.reference_min_battles} comparisons"
                )
            connected = reference_pool(scoring, 1)
            if len(connected) != len(scoring) or baseline not in names:
                raise ValueError(
                    f"{group}/{method}: reference graph must be connected with baseline present"
                )
            values = fit_reference_ratings(scoring, baseline_model=baseline)
            distribution = (
                reference_intervals(
                    scoring,
                    baseline=baseline,
                    bootstraps=bootstraps,
                    seed=seed,
                    group_col=metric.bootstrap_group,
                )
                if bootstraps
                else None
            )
            records.extend(
                dict(
                    **({group_by: group} if group_by else {}),
                    method=method,
                    model=model,
                    rating=value,
                    **(
                        {
                            "ci_low": float(distribution[model].quantile(0.025)),
                            "ci_high": float(distribution[model].quantile(0.975)),
                            "valid_bootstraps": len(distribution),
                        }
                        if distribution is not None
                        else {}
                    ),
                )
                for model, value in values.items()
            )
    return pd.DataFrame(
        records,
        columns=[
            *([group_by] if group_by else []),
            "method",
            "model",
            "rating",
            "ci_low",
            "ci_high",
            "valid_bootstraps",
        ],
    )


def release_report(counts, *, version, labels, rated):
    lines = [
        "# Leaderboard release",
        "",
        f"Version: {version}. Labels: {labels}.",
        "",
        f"Reference comparisons: {counts['total']}. Valid judgments: {counts['valid']}. "
        f"Missing judgments: {counts['missing']}. Panel comparisons: {counts['panel']}.",
    ]
    if rated:
        lines += [
            "",
            "Reference ratings and grouped bootstrap intervals are in ratings.parquet.",
            "The baseline is fixed at 1000; its zero-width interval reflects anchoring.",
        ]
    return "\n".join(lines) + "\n"


def create_release(
    cfg,
    battles,
    panel,
    output,
    *,
    version,
    labels="human",
    heldout=None,
    preparation=None,
    metrics=None,
):
    """Freeze a curated graph and panel, using human labels or the configured judge.

    Frames use the adapter comparison columns. The panel
    also identifies opponent_model/opponent_slot. Curation decides the sample;
    publication never silently prunes unsupported models or changes the panel.
    """
    validate_graph_task(cfg.resolved_task.spec.protocol)
    validate_release_inputs(battles, panel, version=version, labels=labels)
    cfg = cfg.model_copy(deep=True)
    if cfg.preference_settings.calibrate_temperature:
        raise ValueError(
            "Set a fixed protocol.judge.preference_temperature before creating the release"
        )
    configured, observed_metrics = (
        configured_metrics(cfg) if metrics is None else metrics
    )
    if any(
        metric.n_bootstraps and metric.bootstrap_group == "question_id"
        for _, metric in configured
    ):
        # Recorded battles use instruction_index when the adapter has no question_id.
        def with_question_id(frame):
            if "question_id" in frame:
                return frame
            return frame.assign(
                question_id=frame.get("instruction_index", frame.battle_id)
            )

        battles, panel = with_question_id(battles), with_question_id(panel)
    requests = {
        request.name or request.metric: request
        for request in cfg.resolved_task.spec.protocol.scoring.metrics
    }
    rating_scopes = {None: configured}
    for name, metric in configured:
        if metric.n_bootstraps and any(
            metric.bootstrap_group not in frame
            or frame[metric.bootstrap_group].isna().any()
            for frame in (battles, panel)
        ):
            raise ValueError(
                f"Bootstrap group {metric.bootstrap_group!r} must be present on every reference and panel row"
            )
        for field in requests[name].breakdown_by:
            if field in {
                "model",
                "method",
                "rating",
                "ci_low",
                "ci_high",
                "valid_bootstraps",
                "entry_type",
            }:
                raise ValueError(
                    f"Rating breakdown {field!r} conflicts with a rating column"
                )
            if any(
                field not in frame or frame[field].isna().any()
                for frame in (battles, panel)
            ):
                raise ValueError(
                    f"Rating breakdown {field!r} must be present on every reference and panel row"
                )
            rating_scopes.setdefault(field, []).append((name, metric))
    with release_directory(cfg, output) as output:
        if labels == "human":
            outcomes = battles.assign(pref=preference_values(battles.reference_pref))
        else:
            annotations, outcomes, _ = judge_comparisons(
                cfg,
                prepare_reference_comparisons(battles),
            )
            write_annotations(annotations, output / "annotations.parquet")
        valid_outcomes = outcomes.dropna(subset=["pref"])
        counts = {
            "total": len(outcomes),
            "valid": len(valid_outcomes),
            "missing": len(outcomes) - len(valid_outcomes),
            "panel": len(panel),
        }
        rating_tables = []
        for field, methods in rating_scopes.items():
            if methods:
                table = reference_rating_table(
                    outcomes, methods, seed=cfg.run.seed, group_by=field
                )
                keys = [field, "model"] if field else ["model"]
                opponents = panel.rename(columns={"opponent_model": "model"}).set_index(
                    keys
                )
                if not opponents.index.isin(table.set_index(keys).index).all():
                    raise ValueError(
                        "Panel contains an opponent absent from the reference ratings"
                    )
                rating_tables.append(table)
        model_names = sorted(set(outcomes.model_a) | set(outcomes.model_b))
        observed = {
            model: score_metrics(
                cfg, observed_metrics, valid_outcomes, model, human=labels == "human"
            )
            for model in model_names
        }
        (output / "results.json").write_text(
            json.dumps(
                to_jsonable(
                    {
                        "observed_reference_metrics": observed,
                        "judgment_counts": counts,
                    }
                ),
                indent=2,
            )
            + "\n"
        )
        battles.to_parquet(output / "reference_battles.parquet", index=False)
        panel.to_parquet(output / "panel.parquet", index=False)
        write_annotations(outcomes, output / "outcomes.parquet")
        if rating_tables:
            pd.concat(rating_tables, ignore_index=True).to_parquet(
                output / "ratings.parquet", index=False
            )
        if heldout is not None:
            heldout.to_parquet(output / "heldout_battles.parquet", index=False)
        (output / "report.md").write_text(
            release_report(
                counts,
                version=version,
                labels=labels,
                rated=bool(configured),
            )
        )
        return write_manifest(
            cfg,
            output,
            version=version,
            input="graph",
            labels=labels,
            model_names=sorted(set(model_names) | set(panel.opponent_model)),
            rating_metrics=[
                {
                    "name": name,
                    "soft": metric.soft,
                    "breakdown_by": list(requests[name].breakdown_by),
                    "baseline_model": metric.baseline_model,
                    "n_bootstraps": metric.n_bootstraps,
                    "bootstrap_group": metric.bootstrap_group,
                }
                for name, metric in configured
            ],
            preparation=preparation,
            bootstrap_seed=cfg.run.seed,
        )


def release_inputs(release, manifest, ratings, model_outputs=None):
    """Restore frozen data and preparation inputs for the ordinary task runner."""
    from judgearena.benchmarks.pairwise.baselines import BaselinePlan
    from judgearena.datasets.data import CompletionData

    release = Path(release)
    if model_outputs is not None:
        model_outputs = restore_nested_columns(model_outputs)
    if manifest.get("input") in {"independent", "baseline"}:
        instructions = restore_nested_columns(
            pd.read_parquet(release / "instructions.parquet")
        )
        options = {}
        if manifest["input"] == "baseline":
            baselines = restore_nested_columns(
                pd.read_parquet(release / "model_outputs.parquet")
            )
            model_outputs = pd.concat(
                [baselines] + ([model_outputs] if model_outputs is not None else []),
                ignore_index=True,
            )
            assignments = pd.read_parquet(release / "baselines.parquet").set_index(
                "instruction_index"
            )["model"]
            options["baseline_plan"] = BaselinePlan.per_row(assignments)
    else:
        panel = restore_nested_columns(
            pd.read_parquet(release / "panel.parquet")
        ).set_index("battle_id", drop=False)
        instructions = panel.drop(
            columns=[c for c in panel if c.endswith(("_a", "_b"))]
            + ["reference_pref", "opponent_model", "opponent_slot"],
            errors="ignore",
        )
        instructions["instruction_id"] = instructions.index
        opponents = pd.concat(
            [
                rows.filter(regex=f"_{slot}$").rename(
                    columns=lambda key: key[:-2] + "_b"
                )
                for slot, rows in panel.groupby("opponent_slot")
            ]
        ).reindex(panel.index)
        panel = instructions.assign(instruction_index=instructions.index).join(
            opponents
        )
        options = {
            "frozen": {
                "panel": panel,
                "ratings": ratings,
                "methods": manifest["rating_metrics"],
            }
        }
    return CompletionData(instructions, model_outputs), options
