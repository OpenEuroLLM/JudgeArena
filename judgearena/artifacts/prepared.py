"""Write and restore the instructions and opponent answers for a prepared evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from judgearena.artifacts import filenames
from judgearena.artifacts.run import read_metric_data, write_annotations
from judgearena.benchmarks.elo.references import (
    read_reference_ratings,
)
from judgearena.benchmarks.elo.scoring import (
    frozen_metric_inputs,
)
from judgearena.benchmarks.pairwise.calibration import freeze_preference_temperature
from judgearena.benchmarks.pairwise.graph import (
    opponent_panel,
    recorded_battles,
    validate_graph_task,
)
from judgearena.benchmarks.pairwise.judging import (
    prepare_recorded_references,
)
from judgearena.datasets.data import (
    CompletionData,
    PreferenceData,
    restore_nested_columns,
)
from judgearena.tasks.schema import RecordedOpponents

if TYPE_CHECKING:
    from judgearena.config import RunConfig


def write_reference_inputs(cfg: RunConfig, battles: pd.DataFrame, output: Path) -> None:
    """Save historical pairs and any annotations requested by the task."""
    references, annotations, outcomes = prepare_recorded_references(cfg, battles)
    references.to_parquet(output / filenames.REFERENCE_BATTLES, index=False)
    if annotations is not None:
        write_annotations(annotations, output / filenames.ANNOTATIONS)
    if outcomes is not None:
        write_annotations(outcomes, output / filenames.OUTCOMES)


def write_completion_inputs(
    cfg: RunConfig,
    data: CompletionData,
    stage: Path,
) -> tuple[RunConfig, dict[str, object]]:
    """Freeze selected instructions and, for pairwise runs, baseline answers."""
    from judgearena.benchmarks.evaluation import prepare_independent_judge
    from judgearena.benchmarks.pairwise.comparisons import (
        preload_model_outputs,
        prepare_baseline_answers,
        prepare_completion_inputs,
    )

    instructions, plan = prepare_completion_inputs(cfg, data.instructions)
    models = plan.unique_models if plan is not None else []
    if cfg.resolved_protocol.runner == "pairwise" and isinstance(data, PreferenceData):
        battles = recorded_battles(cfg, data)
        cfg = freeze_preference_temperature(cfg, battles)
        write_reference_inputs(cfg, battles, stage)
        models = sorted(set(models) | set(battles.model_a) | set(battles.model_b))
    elif (
        cfg.resolved_protocol.runner == "pairwise"
        and cfg.preference_settings.annotate_references
    ):
        raise ValueError("Historical annotation requires recorded reference battles")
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
    return cfg, dict(
        input="baseline" if plan is not None else "independent",
        model_names=models,
    )


def prepare_answer_inputs(
    cfg: RunConfig,
    output: Path,
    *,
    data: CompletionData | None = None,
    max_reference_comparisons: int | None = None,
) -> tuple[RunConfig, dict[str, object]]:
    """Save the task's selected prompts and opponents. Return its config and manifest fields."""
    from judgearena.benchmarks.pairwise.graph import prepare_reference_panel
    from judgearena.datasets import load_task_data, resolve_dataset_filters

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
        return write_completion_inputs(cfg, data, output)
    rng = np.random.default_rng(cfg.run.seed)
    battles, panel = prepare_reference_panel(
        cfg,
        data,
        max_reference_comparisons=max_reference_comparisons,
        rng=rng,
    )
    instructions = data.instructions.loc[panel.instruction_index.unique()]
    return write_recorded_inputs(
        cfg,
        battles,
        panel,
        output,
        instructions=instructions,
        calibration_rng=rng,
    )


def import_recorded_panel(
    cfg: RunConfig,
    panel_dir: Path,
    output: Path,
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
        instructions=restore_nested_columns(pd.read_parquet(instructions))
        if instructions.is_file()
        else None,
        heldout=pd.read_parquet(heldout) if heldout.is_file() else None,
    )


def validate_recorded_inputs(battles: pd.DataFrame, panel: pd.DataFrame) -> None:
    """Check battle IDs, paired answers, selected opponent slots."""
    if panel.empty:
        raise ValueError("A release requires reference battles and a panel")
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


def write_recorded_inputs(
    cfg: RunConfig,
    battles: pd.DataFrame,
    panel: pd.DataFrame,
    output: Path,
    *,
    heldout: pd.DataFrame | None = None,
    instructions: pd.DataFrame | None = None,
    calibration_rng: np.random.Generator | None = None,
) -> tuple[RunConfig, dict[str, object]]:
    """Freeze a curated graph and panel with the task’s configured metrics.

    Frames use the adapter comparison columns. The panel
    also identifies opponent_model/opponent_slot. Curation decides the sample;
    publication never silently prunes unsupported models or changes the panel.
    """
    validate_graph_task(cfg.resolved_protocol)
    validate_recorded_inputs(battles, panel)
    cfg = freeze_preference_temperature(cfg, battles, rng=calibration_rng)
    if instructions is not None:
        instructions.to_parquet(output / filenames.INSTRUCTIONS)
    panel.to_parquet(output / filenames.PANEL, index=False)
    write_reference_inputs(cfg, battles, output)
    model_names = set(battles.model_a) | set(battles.model_b)
    if heldout is not None:
        heldout.to_parquet(output / filenames.HELDOUT_BATTLES, index=False)
    return cfg, dict(
        input="graph",
        model_names=sorted(set(model_names) | set(panel.opponent_model)),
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
            assignments = baselines.set_index("instruction_index")["model"]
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
                    "methods": manifest.get("rating_metrics", []),
                }
            }
        else:
            options = {"opponent_panel": panel}
            options["sampling_metadata"] = {"sampling_mode": "fixed"}
    if cfg is not None:
        # Filters may refer to original battle columns absent from the saved instructions.
        options["inputs_selected"] = True
    if cfg is not None and cfg.stage != "generate":
        if manifest["schema_version"] >= 3:
            if filenames.REFERENCE_BATTLES in manifest["files"]:
                options["prepared_references"] = restore_nested_columns(
                    pd.read_parquet(release / filenames.REFERENCE_BATTLES)
                )
            return CompletionData(instructions, model_outputs), options
        methods = manifest.get("rating_metrics", [])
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
