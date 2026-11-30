"""Write and restore the instructions and opponent answers for a prepared evaluation."""

from __future__ import annotations

import json
from collections.abc import Mapping
from inspect import signature
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

from judgearena.artifacts import filenames, to_jsonable
from judgearena.artifacts.run import read_metric_data, write_annotations
from judgearena.battles import (
    preference_values,
)
from judgearena.benchmarks.elo.references import (
    fit_panel_ratings,
    read_reference_ratings,
    reference_scopes,
)
from judgearena.benchmarks.elo.scoring import (
    BradleyTerryMetric,
    RatingMetrics,
    frozen_metric_inputs,
)
from judgearena.benchmarks.meta_eval.annotate import prepare_reference_comparisons
from judgearena.benchmarks.pairwise.calibration import freeze_preference_temperature
from judgearena.benchmarks.pairwise.graph import (
    opponent_panel,
    recorded_battles,
    recorded_references,
    scoring_reference_rows,
    validate_graph_task,
)
from judgearena.benchmarks.pairwise.judging import (
    judge_configured_comparisons as judge_comparisons,
)
from judgearena.benchmarks.scoring import (
    MetricRequest,
    _Metric,
    build_metrics,
    score_reference_model,
)
from judgearena.datasets.data import (
    CompletionData,
    PreferenceData,
    restore_nested_columns,
)
from judgearena.tasks.schema import RecordedOpponents

if TYPE_CHECKING:
    from judgearena.config import RunConfig


type ObservedMetrics = list[tuple[MetricRequest, _Metric]]
type PreparedMetrics = tuple[RatingMetrics, ObservedMetrics]
type LabelSource = Literal["human", "judge"]


def configured_metrics(cfg: RunConfig) -> PreparedMetrics:
    """Separate metrics that need a reference scale from those evaluated on observed rows."""
    configured = build_metrics(cfg.resolved_protocol.scoring.metrics, strict=True)
    if not configured:
        raise ValueError("A leaderboard requires at least one metric")
    ratings = []
    observed = []
    for request, metric in configured:
        if isinstance(metric, BradleyTerryMetric) and metric.fit_mode == "frozen":
            ratings.append((request.name or request.metric, metric))
        else:
            observed.append((request, metric))
    return ratings, observed


def save_scoring_references(
    output: Path,
    references: pd.DataFrame,
    metrics: ObservedMetrics,
    *,
    pref_col: str = "reference_pref",
) -> None:
    """Save historical comparisons with pref_col as the label if a metric needs them."""
    if any(
        {"reference_battles", "references"}.intersection(
            signature(metric.calculate).parameters
        )
        for _, metric in metrics
    ):
        references = recorded_references(
            references.assign(reference_pref=references[pref_col])
        )
        write_annotations(
            scoring_reference_rows(references), output / filenames.SCORING_REFERENCES
        )


def reference_outcomes(
    cfg: RunConfig, battles: pd.DataFrame, output: Path, *, labels: LabelSource
) -> pd.DataFrame:
    """Return battle rows with pref from human reference_pref or fresh judge annotations."""
    if labels == "human":
        return battles.assign(pref=preference_values(battles.reference_pref))
    if "battle_id" not in battles:
        battles = battles.assign(battle_id=range(len(battles)))
    annotations, outcomes, _ = judge_comparisons(
        cfg, prepare_reference_comparisons(battles)
    )
    write_annotations(annotations, output / filenames.ANNOTATIONS)
    return outcomes


def write_completion_inputs(
    cfg: RunConfig,
    data: CompletionData,
    stage: Path,
    metrics: PreparedMetrics,
    *,
    labels: LabelSource | None = None,
) -> tuple[RunConfig, dict[str, object]]:
    """Freeze selected instructions and, for pairwise runs, baseline answers."""
    from judgearena.benchmarks.evaluation import prepare_independent_judge
    from judgearena.benchmarks.pairwise.comparisons import (
        preload_model_outputs,
        prepare_baseline_answers,
        prepare_completion_inputs,
    )

    ratings, observed = metrics
    instructions, plan = prepare_completion_inputs(cfg, data.instructions)
    methods = []
    models = plan.unique_models if plan is not None else []
    needs_history = ratings or any(
        "reference_battles" in signature(metric.calculate).parameters
        for _, metric in observed
    )
    if isinstance(data, PreferenceData) and isinstance(
        cfg.resolved_protocol.baseline, RecordedOpponents
    ):
        battles = recorded_battles(cfg, data)
        if labels == "human" and not needs_history:
            raise ValueError(
                "The configured metrics do not consume historical reference labels"
            )
        labels = labels or ("human" if needs_history else "judge")
        references = recorded_references(battles) if labels == "human" else battles
        if ratings:
            panel = instructions.loc[plan.baseline_by_index.index].assign(
                opponent_model=plan.baseline_by_index.to_numpy()
            )
            scopes, methods = reference_scopes(cfg, references, panel, ratings)
        cfg = freeze_preference_temperature(cfg, battles)
        if needs_history:
            outcomes = reference_outcomes(cfg, references, stage, labels=labels)
            save_scoring_references(stage, outcomes, observed, pref_col="pref")
            if labels == "judge":
                write_annotations(outcomes, stage / filenames.OUTCOMES)
            if ratings:
                table = fit_panel_ratings(outcomes, scopes, seed=cfg.run.seed)
                table.to_parquet(stage / filenames.RATINGS, index=False)
                models = sorted(set(models) | set(table.model))
    elif ratings:
        raise ValueError("Frozen ratings require labeled reference battles")
    elif labels == "human":
        raise ValueError("Completion releases use judge labels for submissions")
    if plan is None:
        prepare_independent_judge(cfg, data, instructions)
    else:
        data = preload_model_outputs(data, plan.unique_models)
    instructions.to_parquet(stage / filenames.INSTRUCTIONS)
    if plan is not None:
        outputs = []
        for model, answers in prepare_baseline_answers(cfg, data, instructions, plan):
            if answers.completion.isna().any():
                raise ValueError(f"Missing baseline answers for {model}")
            outputs.append(answers.rename_axis("instruction_index").reset_index())
        pd.concat(outputs, ignore_index=True).to_parquet(
            stage / filenames.MODEL_OUTPUTS, index=False
        )
        plan.baseline_by_index.rename("model").rename_axis(
            "instruction_index"
        ).reset_index().to_parquet(stage / filenames.BASELINES, index=False)
    return cfg, dict(
        input="baseline" if plan is not None else "independent",
        labels=labels or "judge",
        model_names=models,
        rating_metrics=methods,
        bootstrap_seed=cfg.run.seed,
    )


def prepare_answer_inputs(
    cfg: RunConfig,
    output: Path,
    *,
    data: CompletionData | None = None,
    labels: LabelSource | None = None,
    max_reference_comparisons: int | None = None,
) -> tuple[RunConfig, dict[str, object]]:
    """Save the task's selected prompts and opponents. Return its config and manifest fields."""
    from judgearena.benchmarks.pairwise.graph import prepare_reference_panel
    from judgearena.datasets import load_task_data, resolve_dataset_filters

    metrics = configured_metrics(cfg)
    protocol = cfg.resolved_protocol
    recorded = cfg.model.baseline is None and isinstance(
        protocol.baseline, RecordedOpponents
    )
    if max_reference_comparisons is not None and not recorded:
        raise ValueError(
            "max_reference_comparisons requires task-provided recorded battles"
        )
    if data is None:
        data = load_task_data(cfg.resolved_task)
    data = data.select(resolve_dataset_filters(cfg.resolved_task, cfg.run.filters))
    if not recorded:
        return write_completion_inputs(cfg, data, output, metrics, labels=labels)
    rng = np.random.default_rng(cfg.run.seed)
    battles, panel = prepare_reference_panel(
        cfg,
        data,
        labels=labels or "human",
        max_reference_comparisons=max_reference_comparisons,
        ratings=metrics[0],
        rng=rng,
    )
    instructions = data.instructions.loc[panel.instruction_index.unique()]
    if labels is None and (not battles.empty or metrics[0]):
        labels = "human"
    return write_recorded_inputs(
        cfg,
        battles,
        panel,
        output,
        labels=labels,
        metrics=metrics,
        instructions=instructions,
        calibration_rng=rng,
    )


def import_recorded_panel(
    cfg: RunConfig,
    panel_dir: Path,
    output: Path,
    *,
    labels: LabelSource | None = None,
) -> tuple[RunConfig, dict[str, object]]:
    """Import an already selected opponent panel and its historical reference battles."""
    validate_graph_task(cfg.resolved_protocol)
    if cfg.model.baseline is not None:
        raise ValueError(
            "Choose either model.baseline or a leaderboard opponent panel."
        )
    battles = pd.read_parquet(panel_dir / filenames.REFERENCE_BATTLES)
    panel = pd.read_parquet(panel_dir / filenames.PANEL)
    instructions = panel_dir / filenames.INSTRUCTIONS
    heldout = panel_dir / filenames.HELDOUT_BATTLES
    return write_recorded_inputs(
        cfg,
        battles,
        panel,
        output,
        labels=labels or ("human" if not battles.empty else None),
        instructions=restore_nested_columns(pd.read_parquet(instructions))
        if instructions.is_file()
        else None,
        heldout=pd.read_parquet(heldout) if heldout.is_file() else None,
    )


def validate_recorded_inputs(
    battles: pd.DataFrame, panel: pd.DataFrame, labels: LabelSource | None
) -> None:
    """Check battle IDs, paired answers, selected opponent slots and required human labels."""
    if labels not in {None, "human", "judge"}:
        raise ValueError("labels must be human or judge")
    if panel.empty:
        raise ValueError("A release requires reference battles and a panel")
    if battles.empty and labels is not None:
        raise ValueError(f"No usable {labels} reference battles available")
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
        if missing or frame.loc[:, list(required)].isna().to_numpy().any():
            raise ValueError(f"Invalid {name} columns: {sorted(missing)}")
        if frame.battle_id.duplicated().any():
            raise ValueError(f"Duplicate battle IDs in {name}")
    if "candidate_slot" in panel and not panel.candidate_slot.isin(["a", "b"]).all():
        raise ValueError("Panel candidate_slot must be a or b")
    if not panel.opponent_slot.isin(["a", "b"]).all():
        raise ValueError("Panel opponent_slot must be a or b")
    columns = [
        "opponent_slot",
        "opponent_model",
        "model_a",
        "model_b",
        "completion_a",
        "completion_b",
    ]
    rows = panel.loc[:, columns].itertuples(index=False, name=None)
    for slot, opponent, model_a, model_b, answer_a, answer_b in rows:
        model, answer = (model_a, answer_a) if slot == "a" else (model_b, answer_b)
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError("Panel opponent has an empty answer")
        if opponent != model:
            raise ValueError("Panel opponent does not match its selected slot")
    if labels == "human" and (
        "reference_pref" not in battles or battles.reference_pref.isna().any()
    ):
        raise ValueError("Human releases require reference_pref on every battle")


def write_recorded_inputs(
    cfg: RunConfig,
    battles: pd.DataFrame,
    panel: pd.DataFrame,
    output: Path,
    *,
    labels: LabelSource | None = "human",
    heldout: pd.DataFrame | None = None,
    instructions: pd.DataFrame | None = None,
    calibration_rng: np.random.Generator | None = None,
    metrics: PreparedMetrics | None = None,
) -> tuple[RunConfig, dict[str, object]]:
    """Freeze a curated graph and panel, using human labels or the configured judge.

    Frames use the adapter comparison columns. The panel
    also identifies opponent_model/opponent_slot. Curation decides the sample;
    publication never silently prunes unsupported models or changes the panel.
    """
    validate_graph_task(cfg.resolved_protocol)
    validate_recorded_inputs(battles, panel, labels)
    configured, observed_metrics = (
        configured_metrics(cfg) if metrics is None else metrics
    )
    if labels is None and (not battles.empty or configured):
        raise ValueError(
            "An unlabeled panel cannot supply historical reference ratings"
        )
    if any(
        metric.n_bootstraps and metric.bootstrap_group == "question_id"
        for _, metric in configured
    ):

        def with_question_id(frame: pd.DataFrame) -> pd.DataFrame:
            """Fill an absent question_id column from instruction_index or, failing that, battle_id."""
            if "question_id" in frame:
                return frame
            return frame.assign(
                question_id=frame.get("instruction_index", frame.battle_id)
            )

        battles, panel = with_question_id(battles), with_question_id(panel)
    rating_scopes, methods = reference_scopes(cfg, battles, panel, configured)
    cfg = freeze_preference_temperature(cfg, battles, rng=calibration_rng)
    if instructions is not None:
        instructions.to_parquet(output / filenames.INSTRUCTIONS)
    battles.to_parquet(output / filenames.REFERENCE_BATTLES, index=False)
    panel.to_parquet(output / filenames.PANEL, index=False)
    if labels is None:
        return cfg, dict(
            input="graph",
            labels=None,
            model_names=sorted(panel.opponent_model.unique()),
            rating_metrics=[],
        )
    outcomes = reference_outcomes(cfg, battles, output, labels=labels)
    valid_outcomes = outcomes.dropna(subset=["pref"])
    counts = {
        "total": len(outcomes),
        "valid": len(valid_outcomes),
        "missing": len(outcomes) - len(valid_outcomes),
        "panel": len(panel),
    }
    ratings = fit_panel_ratings(outcomes, rating_scopes, seed=cfg.run.seed)
    model_names = sorted(set(outcomes.model_a) | set(outcomes.model_b))
    # Joint ratings compare a submitted candidate against the whole graph.
    historical_metrics = [
        (request, metric)
        for request, metric in observed_metrics
        if not isinstance(metric, BradleyTerryMetric)
    ]
    observed = {
        model: score_reference_model(
            cfg, historical_metrics, valid_outcomes, model, human=labels == "human"
        )
        for model in model_names
    }
    (output / filenames.RESULTS).write_text(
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
    save_scoring_references(output, outcomes, observed_metrics, pref_col="pref")
    write_annotations(outcomes, output / filenames.OUTCOMES)
    if not ratings.empty:
        ratings.to_parquet(output / filenames.RATINGS, index=False)
    if heldout is not None:
        heldout.to_parquet(output / filenames.HELDOUT_BATTLES, index=False)
    return cfg, dict(
        input="graph",
        labels=labels,
        model_names=sorted(set(model_names) | set(panel.opponent_model)),
        rating_metrics=methods,
        bootstrap_seed=cfg.run.seed,
    )


def read_answer_inputs(
    release: str | Path,
    manifest: Mapping[str, Any],
    *,
    model_outputs: pd.DataFrame | None = None,
    cfg: RunConfig | None = None,
    ratings: pd.DataFrame | None = None,
) -> tuple[CompletionData, dict[str, Any]]:
    """Restore instructions and model outputs, plus runner options for this release.

    With cfg, bind the saved panel or baseline assignments and any scoring inputs
    needed by that stage. Without cfg, graph releases expose the panel for inspection.
    """
    from judgearena.benchmarks.pairwise.baselines import BaselinePlan
    from judgearena.datasets.data import CompletionData

    release = Path(release)
    if model_outputs is not None:
        model_outputs = restore_nested_columns(model_outputs)
    options: dict[str, Any] = {}
    if manifest.get("input") in {"independent", "baseline"}:
        instructions = restore_nested_columns(
            pd.read_parquet(release / filenames.INSTRUCTIONS)
        )
        if manifest["input"] == "baseline":
            baselines = restore_nested_columns(
                pd.read_parquet(release / filenames.MODEL_OUTPUTS)
            )
            model_outputs = pd.concat(
                [baselines] + ([model_outputs] if model_outputs is not None else []),
                ignore_index=True,
            )
            assignments = pd.read_parquet(release / filenames.BASELINES).set_index(
                "instruction_index"
            )["model"]
            options["baseline_plan"] = BaselinePlan.per_row(assignments)
    else:
        rows = restore_nested_columns(pd.read_parquet(release / filenames.PANEL))
        if filenames.INSTRUCTIONS in manifest["files"]:
            instructions = restore_nested_columns(
                pd.read_parquet(release / filenames.INSTRUCTIONS)
            )
            panel = opponent_panel(rows.reset_index(drop=True))
        else:
            # Previously saved and manually curated panels identify prompts by battle ID.
            rows = rows.set_index("battle_id", drop=False)
            panel = opponent_panel(rows).drop(columns="reference_pref", errors="ignore")
            panel["instruction_id"] = panel.index
            instructions = panel.drop(columns=panel.filter(regex="_b$").columns)
            panel["instruction_index"] = panel.index
        if cfg is None:
            # Python callers can inspect a panel without binding a candidate.
            options = {
                "frozen": {
                    "panel": panel,
                    "ratings": ratings,
                    "methods": manifest["rating_metrics"],
                }
            }
        else:
            options = {"opponent_panel": panel}
            options["sampling_metadata"] = {"sampling_mode": "fixed"}
    if cfg is not None:
        # Filters may refer to original battle columns absent from the saved instructions.
        options["inputs_selected"] = True
    if cfg is not None and cfg.stage != "generate":
        methods = manifest["rating_metrics"]
        requests = cfg.resolved_protocol.scoring.metrics
        runtime = {}
        if methods:
            ratings = read_reference_ratings(release, manifest)
            metrics, runtime = frozen_metric_inputs(
                requests,
                ratings=ratings,
                methods=methods,
                group_by=manifest.get("group_by", "lang"),
            )
            options["metrics"] = metrics
        if filenames.SCORING_REFERENCES in manifest["files"]:
            references = read_metric_data(release / filenames.SCORING_REFERENCES)
            shared: dict[str, object] = {"reference_battles": references}
            if "baseline_plan" not in options:
                shared["references"] = sorted(
                    set(references.model_a) | set(references.model_b)
                )
            for request in requests:
                runtime.setdefault(request.name or request.metric, shared)
        if runtime:
            options["metric_runtime"] = runtime
    return CompletionData(instructions, model_outputs), options
