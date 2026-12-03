"""Shared answer generation, judging, metrics, and artifacts for model evaluation."""

from __future__ import annotations

from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from judgearena.artifacts import (
    filenames,
    prepare_run_directory,
    run_logging,
    write_annotations,
    write_run_metadata_safely,
)
from judgearena.artifacts.evaluation import finish_evaluation
from judgearena.artifacts.generation import read_answers, save_generation
from judgearena.battles import judged_battles
from judgearena.benchmarks.execution import build_judge
from judgearena.benchmarks.inputs import SelectedInputs, select_inputs
from judgearena.benchmarks.pairwise.calibration import freeze_preference_temperature
from judgearena.benchmarks.pairwise.comparisons import (
    preload_model_outputs,
    prepare_answers,
    prepare_comparisons,
)
from judgearena.benchmarks.pairwise.graph import (
    opponent_panel as bind_opponents,
)
from judgearena.benchmarks.pairwise.graph import (
    prepare_candidate_comparisons,
    scoring_reference_rows,
)
from judgearena.benchmarks.pairwise.judging import (
    prepare_pairwise_judging,
    prepare_recorded_references,
)
from judgearena.benchmarks.scoring import (
    build_metrics,
    calculate_metrics,
    validate_metric_references,
)
from judgearena.datasets import load_task_data
from judgearena.datasets.data import with_instruction_metadata
from judgearena.evaluate import (
    prepare_single_answer_judging,
    resolve_run_judge_prompt,
)
from judgearena.judging import answer_samples, prepare_checker
from judgearena.log import get_logger
from judgearena.prompts.registry import ResolvedJudgePrompt, prompt_metadata
from judgearena.reports import AnnotationReport, BattleReport, ComparisonReport
from judgearena.tasks.schema import ResolvedTaskSpec
from judgearena.tasks.schema.pairwise import CheckerSpec

if TYPE_CHECKING:
    from judgearena.benchmarks.pairwise.baselines import BaselinePlan
    from judgearena.benchmarks.scoring import ConfiguredMetrics, MetricRuntime
    from judgearena.config import RunConfig
    from judgearena.datasets.data import CompletionData

logger = get_logger(__name__)


def _answer_columns(data, generation_mode):
    columns = {"model", "completion"}
    if data.model_outputs is not None:
        columns.update(set(data.model_outputs) - {"instruction_index"})
    if generation_mode in (
        "multi_turn_chat",
        "provided_messages",
    ):
        columns.add("messages")
    return columns


def prepare_independent_judge(cfg, data, instructions):
    """Resolve the single-answer judge before generating candidate answers."""
    spec = cfg.resolved_task.spec.protocol.judge
    if isinstance(spec, CheckerSpec):
        return prepare_checker(spec.checker), None
    prompt = resolve_run_judge_prompt(
        cfg.resolved_task,
        cfg.judge,
        multi_turn=cfg.resolved_task.spec.protocol.generation.mode == "multi_turn_chat",
    )
    columns = set(instructions) | _answer_columns(
        data, cfg.resolved_task.spec.protocol.generation.mode
    )
    if "messages" in instructions:
        columns.add("input_messages")
    run = prepare_single_answer_judging(
        cfg, prompt, instructions, available_columns=columns
    )
    return lambda samples: run(build_judge(cfg), samples), prompt


@run_logging()
def run_evaluation(
    cfg: RunConfig,
    resolved_task: ResolvedTaskSpec | None = None,
    *,
    data: CompletionData | None = None,
    prepared: SelectedInputs | None = None,
    output_dir: str | Path | None = None,
    baseline_plan: BaselinePlan | None = None,
    opponent_panel: pd.DataFrame | None = None,
    metrics: ConfiguredMetrics | None = None,
    metric_runtime: MetricRuntime | None = None,
) -> Path | pd.Series | pd.DataFrame:
    """Load or generate answers, judge them, and save annotations and metrics.

    Each opponent_panel row identifies a prompt by instruction_index and supplies
    one saved opponent answer in model_b and completion_b.
    A restored selection already contains the final prompts and scoring history.
    metric_runtime supplies per-metric scoring overrides.

    Generation returns the saved answer manifest path. Evaluation returns its
    manifest path for an explicit output directory, or the annotation table
    (single-answer) or preference series (pairwise) otherwise.
    """

    run_started_at = datetime.now(UTC)

    cfg = cfg.for_task(resolved_task)
    resolved_task = cfg.resolved_task
    assert resolved_task is not None and cfg.model.name is not None
    independent = resolved_task.spec.protocol.runner == "single_answer"
    task_data = data if data is not None else load_task_data(resolved_task)
    comparison_rng = np.random.default_rng(cfg.run.seed)
    if prepared is None:
        task_data, selected = select_inputs(
            cfg,
            task_data,
            comparison_rng,
            baseline_plan=baseline_plan,
            opponent_panel=opponent_panel,
        )
    else:
        if opponent_panel is not None or baseline_plan is not None:
            raise ValueError("Prepared inputs already specify the opponents")
        selected = prepared
    instructions_df = selected.instructions
    baseline_plan = selected.baseline_plan
    opponent_panel = (
        bind_opponents(selected.recorded_panel)
        if selected.recorded_panel is not None
        else selected.supplied_panel
    )
    if opponent_panel is not None:
        opponent_panel = with_instruction_metadata(opponent_panel, instructions_df)
    # Restored history already contains any judgments requested at creation.
    battles = selected.history if prepared is None else None
    task_data = preload_model_outputs(
        task_data,
        ([] if cfg.answers is not None else [cfg.model.name])
        + (baseline_plan.unique_models if baseline_plan else []),
    )

    if cfg.answers is not None:
        saved = read_answers(cfg.answers, cfg, instructions_df)
        outputs = task_data.model_outputs
        if outputs is not None:
            saved = pd.concat(
                [outputs.loc[outputs.model != cfg.model.name], saved], ignore_index=True
            )
        task_data = replace(task_data, model_outputs=saved)
    if cfg.stage == "generate":
        folder = prepare_run_directory(
            cfg,
            output_dir
            or Path(cfg.run.result_folder)
            / f"{cfg.task}-{cfg.model.name.replace('/', '_')}-generate-{run_started_at:%Y%m%d_%H%M%S}",
        )
        answers = prepare_answers(
            cfg, task_data, instructions_df, cfg.model.name, role="A"
        )
        manifest = save_generation(folder, cfg, instructions_df, answers)
        logger.info("Saved candidate answers to %s.", folder / filenames.ANSWERS)
        return manifest

    if (
        not independent
        and prepared is None
        and battles is None
        and cfg.preference_settings.annotate_references
    ):
        raise ValueError("Historical annotation requires recorded reference battles")
    if metrics is None:
        metrics = build_metrics(resolved_task.spec.protocol.scoring.metrics)
    history = selected.history
    if history is not None:
        annotate = battles is not None and cfg.preference_settings.annotate_references
        metrics = validate_metric_references(
            metrics,
            history,
            annotate_references=annotate,
            runtime_by_metric=metric_runtime,
        )
        if annotate:
            cfg = freeze_preference_temperature(cfg, history, rng=comparison_rng)
    name = f"{cfg.task}-{cfg.model.name}-{cfg.judge_name}"
    if independent:
        judge, resolved_prompt = prepare_independent_judge(
            cfg, task_data, instructions_df
        )
    else:
        resolved_prompt = resolve_run_judge_prompt(
            resolved_task,
            cfg.judge,
            multi_turn=resolved_task.spec.protocol.generation.mode == "multi_turn_chat",
        )
        context = opponent_panel if opponent_panel is not None else instructions_df
        output_columns = _answer_columns(
            task_data, resolved_task.spec.protocol.generation.mode
        )
        available_columns = set(context) | {
            f"{column}_{slot}" for column in output_columns for slot in ("a", "b")
        }
        if opponent_panel is not None:
            available_columns.update(
                ("instruction_id", "question_id", "cache_orientation", "source")
            )
        if resolved_task.spec.protocol.judge.turns is not None:
            available_columns.update(
                ("turn", "question_id", "source_instruction_index")
            )
        judge, default_temperature = prepare_pairwise_judging(
            cfg,
            resolved_prompt,
            context,
            available_columns=available_columns,
            reference_battles=battles,
            calibration_rng=comparison_rng
            if selected.recorded_panel is not None
            else None,
            # Sampled battles already randomize candidate orientation.
            swap_mode="fixed"
            if opponent_panel is not None
            and "candidate_slot" in opponent_panel
            and cfg.judge.swap_mode != "both"
            else None,
        )
        if baseline_plan is not None:
            name = f"{cfg.task}-{cfg.model.name}-{baseline_plan.display_name}-{cfg.judge_name}-{cfg.judge.swap_mode}"

    name = name.replace("/", "_")
    run_ts = run_started_at.strftime("%Y%m%d_%H%M%S")
    res_folder = prepare_run_directory(
        cfg,
        output_dir
        if output_dir is not None
        else Path(cfg.run.result_folder) / f"{name}-{run_ts}",
    )

    logger.info(
        "Evaluating %s on %s with judge %s.", cfg.model.name, cfg.task, cfg.judge_name
    )
    answers = prepare_answers(cfg, task_data, instructions_df, cfg.model.name, role="A")
    if independent:
        samples = answer_samples(instructions_df, answers)
        annotations, prompts = judge(samples)
        judgment_metadata = {"judge_prompts": prompt_metadata(prompts)}
    elif opponent_panel is not None:
        samples, source_ids = prepare_candidate_comparisons(
            opponent_panel,
            answers,
            turns=resolved_task.spec.protocol.judge.turns,
        )
    else:
        samples, source_ids = prepare_comparisons(
            cfg, task_data, instructions_df, baseline_plan, answers=answers
        )
    if not independent:
        judge_chat_model = build_judge(cfg, default_temperature=default_temperature)
        annotations, outcomes, judgment_metadata = judge(
            judge_chat_model, samples, source_ids=source_ids
        )
    # Keep the judgments available if reference annotation or scoring fails.
    annotations = annotations.assign(judge=cfg.judge_name)
    write_annotations(
        annotations,
        res_folder
        / ("annotations.csv" if output_dir is not None else f"{name}-annotations.csv"),
    )

    metric_data = (
        annotations
        if independent
        else judged_battles(
            outcomes,
            evaluation_model=cfg.model.name,
            judge=cfg.judge_name,
            judge_temperature=cfg.judge.temperature,
            judge_max_out_tokens=cfg.judge.max_out_tokens,
        )
    )
    reference_outcomes = None
    reference_annotations = None
    reference_battles = selected.history
    if battles is not None:
        reference_battles, reference_annotations, reference_outcomes = (
            prepare_recorded_references(cfg, battles, model=judge_chat_model)
        )
    reference_rows = (
        scoring_reference_rows(reference_battles)
        if battles is not None and reference_battles is not None
        else None
    )
    metric_results = calculate_metrics(
        metric_data,
        metrics,
        runtime={
            "seed": cfg.run.seed,
            "reference_battles": reference_battles,
            "references": (
                baseline_plan.unique_models
                if baseline_plan
                else sorted(
                    set(reference_battles.model_a) | set(reference_battles.model_b)
                )
                if reference_battles is not None
                else sorted(metric_data.baseline.unique())
                if opponent_panel is not None
                else []
            ),
        },
        runtime_by_metric=metric_runtime,
    )

    result = _EvaluationResult(
        samples=samples,
        answers=answers,
        annotations=annotations,
        metric_data=metric_data,
        scores=metric_results,
        judgment_metadata=judgment_metadata,
        preferences=None if independent else outcomes["pref"].rename(None),
        reference_battles=reference_rows,
        reference_annotations=reference_annotations,
        reference_outcomes=reference_outcomes,
    )
    manifest = _save_evaluation(
        cfg,
        selected,
        result,
        res_folder,
        report_name=filenames.RESULTS
        if output_dir is not None
        else f"results-{name}.json",
        resolved_prompt=resolved_prompt,
        metrics=metrics,
        run_started_at=run_started_at,
    )
    if output_dir is not None:
        return manifest
    return annotations if result.preferences is None else result.preferences


@dataclass(frozen=True)
class _EvaluationResult:
    """Scored rows and raw judgments from one completed answer evaluation."""

    samples: pd.DataFrame
    answers: pd.DataFrame
    annotations: pd.DataFrame
    metric_data: pd.DataFrame
    scores: dict[str, dict[str, object]]
    judgment_metadata: dict[str, object]
    preferences: pd.Series | None
    reference_battles: pd.DataFrame | None
    reference_annotations: pd.DataFrame | None
    reference_outcomes: pd.DataFrame | None


def _save_evaluation(
    cfg: RunConfig,
    selected: SelectedInputs,
    result: _EvaluationResult,
    res_folder: Path,
    *,
    report_name: str,
    resolved_prompt: ResolvedJudgePrompt | None,
    metrics: ConfiguredMetrics,
    run_started_at: datetime,
) -> Path:
    """Render the report and save its inputs and results before checksumming the run."""
    independent = result.preferences is None
    baseline_plan = selected.baseline_plan
    panel = (
        selected.recorded_panel
        if selected.recorded_panel is not None
        else selected.supplied_panel
    )
    metadata = {
        **(resolved_prompt.metadata() if resolved_prompt else {}),
        **result.judgment_metadata,
        "strip_thinking_before_judging": cfg.judge.strip_thinking_before_judging,
        "battle_thinking_token_budget": cfg.judge.battle_thinking_token_budget,
    }
    if independent:
        report = AnnotationReport(
            task=cfg.task,
            model=cfg.model.name,
            judge_model=cfg.judge_name,
            metrics=result.scores,
            num_samples=len(result.annotations),
            metadata=metadata,
            result_folder=str(res_folder),
        )
    elif panel is not None:
        report = ComparisonReport(
            arena=cfg.resolved_task.task,
            judge_model=cfg.judge_name,
            metrics=result.scores,
            num_battles=len(panel),
            model_name=cfg.model.name,
            sampling_metadata={
                **(selected.sampling_metadata or {}),
                **result.judgment_metadata,
            },
        )
    else:
        report = BattleReport(
            task=cfg.task,
            model_a=cfg.model.name,
            model_b=baseline_plan.display_name,
            judge_model=cfg.judge_name,
            metrics=result.scores,
            swap_mode=cfg.judge.swap_mode,
            result_folder=str(res_folder),
            preferences=result.preferences.tolist(),
            metadata={
                "baseline_models": baseline_plan.unique_models,
                **metadata,
            },
        )
    report.render(metrics)
    report_path = report.save(res_folder / report_name)
    eval_instruction_index = (
        result.annotations["instruction_index"].drop_duplicates().tolist()
    )
    evaluated = result.samples.loc[eval_instruction_index]

    write_run_metadata_safely(
        task=cfg.resolved_task,
        output_dir=res_folder,
        entrypoint="judgearena.benchmarks.evaluation.run_evaluation",
        run=cfg.model_dump(),
        results=report.to_dict(),
        input_payloads={
            "instruction_index": eval_instruction_index,
            "instructions": evaluated["instruction"].tolist(),
            **(
                {"completions": evaluated["completion"].tolist()}
                if independent
                else {
                    "completions_A": evaluated["completion_a"].tolist(),
                    "completions_B": evaluated["completion_b"].tolist(),
                    "baseline_model_B": evaluated["model_b"].tolist(),
                }
            ),
            **{
                column: evaluated[column].tolist()
                for column in ("messages", "messages_a", "messages_b")
                if column in evaluated
            },
        },
        judge_system_prompt=resolved_prompt.system_prompt if resolved_prompt else None,
        judge_user_prompt_template=resolved_prompt.user_prompt_template
        if resolved_prompt
        else None,
        judge_prompt_variants=result.judgment_metadata["judge_prompts"],
        started_at_utc=run_started_at,
    )

    answers = result.answers.rename_axis("instruction_index").reset_index()
    frames = {
        "answers": (filenames.ANSWERS, answers),
        "annotations": (filenames.ANNOTATIONS, result.annotations),
        "reference_battles": (
            filenames.RUN_REFERENCE_BATTLES,
            result.reference_battles,
        ),
        "reference_annotations": (
            filenames.RUN_REFERENCE_ANNOTATIONS,
            result.reference_annotations,
        ),
        "reference_outcomes": (
            filenames.RUN_REFERENCE_OUTCOMES,
            result.reference_outcomes,
        ),
    }
    if not independent:
        frames["metric_data"] = (filenames.OUTCOMES, result.metric_data)

    artifacts = {"report": report_path}
    for role, (filename, frame) in frames.items():
        if frame is not None:
            artifacts[role] = res_folder / filename
            write_annotations(frame, artifacts[role])
    if independent:
        artifacts["metric_data"] = artifacts["annotations"]
    return finish_evaluation(
        res_folder,
        report,
        model=cfg.model.name,
        artifacts=artifacts,
    )
