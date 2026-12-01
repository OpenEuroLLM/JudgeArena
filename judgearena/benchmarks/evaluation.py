"""Shared answer generation, judging, metrics, and artifacts for model evaluation."""

from __future__ import annotations

from dataclasses import replace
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
from judgearena.benchmarks.elo.scoring import validate_reference_preferences
from judgearena.benchmarks.execution import build_judge
from judgearena.benchmarks.pairwise.calibration import freeze_preference_temperature
from judgearena.benchmarks.pairwise.comparisons import (
    preload_model_outputs,
    prepare_answers,
    prepare_comparisons,
    prepare_completion_inputs,
)
from judgearena.benchmarks.pairwise.graph import (
    prepare_candidate_comparisons,
    prepare_recorded_opponents,
    recorded_battles,
    scoring_reference_rows,
    validate_graph_task,
)
from judgearena.benchmarks.pairwise.judging import (
    prepare_pairwise_judging,
    prepare_recorded_references,
)
from judgearena.benchmarks.scoring import build_metrics, calculate_metrics
from judgearena.datasets import load_task_data, resolve_dataset_filters
from judgearena.datasets.data import PreferenceData, with_instruction_metadata
from judgearena.evaluate import (
    prepare_single_answer_judging,
    resolve_run_judge_prompt,
)
from judgearena.judging import answer_samples
from judgearena.log import get_logger
from judgearena.prompts.registry import prompt_metadata
from judgearena.reports import AnnotationReport, BattleReport, ComparisonReport
from judgearena.tasks.schema import RecordedOpponents, ResolvedTaskSpec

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


def prepare_independent_judge(cfg, data, instructions, prompt=None):
    """Validate single-answer prompts against the fields preparation can supply."""
    if prompt is None:
        prompt = resolve_run_judge_prompt(
            cfg.resolved_task,
            cfg.judge,
            multi_turn=cfg.resolved_task.spec.protocol.generation.mode
            == "multi_turn_chat",
        )
    columns = set(instructions) | _answer_columns(
        data, cfg.resolved_task.spec.protocol.generation.mode
    )
    if "messages" in instructions:
        columns.add("input_messages")
    return prepare_single_answer_judging(
        cfg, prompt, instructions, available_columns=columns
    )


@run_logging()
def run_evaluation(
    cfg: RunConfig,
    resolved_task: ResolvedTaskSpec | None = None,
    *,
    data: CompletionData | None = None,
    inputs_selected: bool = False,
    output_dir: str | Path | None = None,
    baseline_plan: BaselinePlan | None = None,
    opponent_panel: pd.DataFrame | None = None,
    metrics: ConfiguredMetrics | None = None,
    prepared_references: pd.DataFrame | None = None,
    metric_runtime: MetricRuntime | None = None,
    sampling_metadata: dict[str, object] | None = None,
) -> Path | pd.Series | pd.DataFrame:
    """Load or generate answers, judge them, and save annotations and metrics.

    Each opponent_panel row identifies a prompt by instruction_index and supplies
    one saved opponent answer in model_b and completion_b. Set inputs_selected
    for a release whose filters, instruction selection and baseline plan have
    already been applied. prepared_references supplies saved historical pairs directly
    to scoring, including any judgments recorded at release creation. metric_runtime maps metric request names to keyword
    overrides for scoring.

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
    if opponent_panel is not None and cfg.model.baseline is not None:
        raise ValueError("Choose either model.baseline or a supplied opponent panel.")
    recorded = isinstance(resolved_task.spec.protocol.baseline, RecordedOpponents)
    should_sample_opponents = (
        recorded
        and opponent_panel is None
        and baseline_plan is None
        and cfg.model.baseline is None
    )
    if not inputs_selected and (
        opponent_panel is None or isinstance(task_data, PreferenceData)
    ):
        task_data = task_data.select(
            resolve_dataset_filters(resolved_task, cfg.run.filters)
        )
    battles = (
        recorded_battles(cfg, task_data)
        if should_sample_opponents
        or (not independent and isinstance(task_data, PreferenceData))
        else None
    )
    if should_sample_opponents and battles is not None:
        opponent_panel, sampling_metadata = prepare_recorded_opponents(
            cfg, battles, rng=comparison_rng
        )
    if inputs_selected and opponent_panel is None:
        instructions_df = task_data.instructions
    elif opponent_panel is None:
        instructions_df, baseline_plan = prepare_completion_inputs(
            cfg, task_data.instructions, baseline_plan=baseline_plan
        )
    else:
        validate_graph_task(resolved_task.spec.protocol)
        if "model_a" in opponent_panel or not {
            "model_b",
            "completion_b",
            "instruction_index",
        } <= set(opponent_panel):
            raise ValueError(
                "Each panel row must supply instruction_index, model_b and completion_b for one opponent."
            )
        instruction_ids = pd.Index(opponent_panel["instruction_index"])
        instructions_df = task_data.instructions.loc[instruction_ids.unique()]
        if not should_sample_opponents:
            opponent_panel = with_instruction_metadata(opponent_panel, instructions_df)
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
        and not inputs_selected
        and battles is None
        and cfg.preference_settings.annotate_references
    ):
        raise ValueError("Historical annotation requires recorded reference battles")
    if metrics is None:
        metrics = build_metrics(resolved_task.spec.protocol.scoring.metrics)
    if prepared_references is not None:
        validate_reference_preferences(
            prepared_references,
            [metric for _, metric in metrics],
            annotate_references=False,
        )
    if battles is not None:
        validate_reference_preferences(
            battles,
            (
                metric
                for request, metric in metrics
                if not {"reference_ratings", "reference_battles"}.intersection(
                    (metric_runtime or {}).get(request.name or request.metric, {})
                )
            ),
            annotate_references=cfg.preference_settings.annotate_references,
        )
        if cfg.preference_settings.annotate_references:
            cfg = freeze_preference_temperature(cfg, battles, rng=comparison_rng)
    resolved_prompt = resolve_run_judge_prompt(
        resolved_task,
        cfg.judge,
        multi_turn=resolved_task.spec.protocol.generation.mode == "multi_turn_chat",
    )
    name = f"{cfg.task}-{cfg.model.name}-{cfg.judge.model}"
    if independent:
        judge = prepare_independent_judge(
            cfg, task_data, instructions_df, resolved_prompt
        )
    else:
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
            calibration_rng=comparison_rng if should_sample_opponents else None,
            # Sampled battles already randomize candidate orientation.
            swap_mode="fixed"
            if opponent_panel is not None
            and (should_sample_opponents or "candidate_slot" in opponent_panel)
            and cfg.judge.swap_mode != "both"
            else None,
        )
        if baseline_plan is not None:
            name = f"{cfg.task}-{cfg.model.name}-{baseline_plan.display_name}-{cfg.judge.model}-{cfg.judge.swap_mode}"

    name = name.replace("/", "_")
    run_ts = run_started_at.strftime("%Y%m%d_%H%M%S")
    res_folder = prepare_run_directory(
        cfg,
        output_dir
        if output_dir is not None
        else Path(cfg.run.result_folder) / f"{name}-{run_ts}",
    )

    logger.info(
        "Evaluating %s on %s with judge %s.", cfg.model.name, cfg.task, cfg.judge.model
    )
    answers = prepare_answers(cfg, task_data, instructions_df, cfg.model.name, role="A")
    if independent:
        samples = answer_samples(instructions_df, answers)
        annotations, prompts = judge(build_judge(cfg), samples)
        judgment_metadata = {"judge_prompts": prompt_metadata(prompts)}
    elif opponent_panel is not None:
        samples, source_ids = prepare_candidate_comparisons(
            opponent_panel,
            answers,
            rng=comparison_rng if should_sample_opponents else None,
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
    judge_prompt_variants = judgment_metadata["judge_prompts"]
    annotations = annotations.assign(judge=cfg.judge.model)
    write_annotations(annotations, res_folder / f"{name}-annotations.csv")

    metric_data = (
        annotations
        if independent
        else judged_battles(
            outcomes,
            evaluation_model=cfg.model.name,
            judge=cfg.judge.model,
            judge_temperature=cfg.judge.temperature,
            judge_max_out_tokens=cfg.judge.max_out_tokens,
        )
    )
    reference_outcomes = None
    reference_annotations = None
    reference_battles = prepared_references
    if battles is not None:
        reference_battles, reference_annotations, reference_outcomes = (
            prepare_recorded_references(cfg, battles, model=judge_chat_model)
        )
    reference_scores = (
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

    metadata = {
        **resolved_prompt.metadata(),
        **judgment_metadata,
        "strip_thinking_before_judging": cfg.judge.strip_thinking_before_judging,
        "battle_thinking_token_budget": cfg.judge.battle_thinking_token_budget,
    }
    if independent:
        report = AnnotationReport(
            task=cfg.task,
            model=cfg.model.name,
            judge_model=cfg.judge.model,
            metrics=metric_results,
            num_samples=len(annotations),
            metadata=metadata,
            result_folder=str(res_folder),
        )
        result = annotations
    elif opponent_panel is not None:
        result = outcomes["pref"].rename(None)
        report = ComparisonReport(
            arena=resolved_task.task,
            judge_model=cfg.judge.model,
            metrics=metric_results,
            num_battles=len(opponent_panel),
            model_name=cfg.model.name,
            sampling_metadata={**(sampling_metadata or {}), **judgment_metadata},
        )
    else:
        result = outcomes["pref"].rename(None)
        report = BattleReport(
            task=cfg.task,
            model_a=cfg.model.name,
            model_b=baseline_plan.display_name,
            judge_model=cfg.judge.model,
            metrics=metric_results,
            swap_mode=cfg.judge.swap_mode,
            result_folder=str(res_folder),
            preferences=result.tolist(),
            metadata={
                "baseline_models": baseline_plan.unique_models,
                **metadata,
            },
        )
    results = report.to_dict()
    report.render(metrics)
    report_path = report.save(
        res_folder
        / (filenames.RESULTS if output_dir is not None else f"results-{name}.json")
    )

    eval_instruction_index = annotations["instruction_index"].drop_duplicates().tolist()
    evaluated = samples.loc[eval_instruction_index]

    write_run_metadata_safely(
        task=cfg.resolved_task,
        output_dir=res_folder,
        entrypoint="judgearena.benchmarks.evaluation.run_evaluation",
        run=cfg.model_dump(),
        results=results,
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
        judge_system_prompt=resolved_prompt.system_prompt,
        judge_user_prompt_template=resolved_prompt.user_prompt_template,
        judge_prompt_variants=judge_prompt_variants,
        started_at_utc=run_started_at,
    )

    write_annotations(
        answers.rename_axis("instruction_index").reset_index(),
        res_folder / filenames.ANSWERS,
    )
    write_annotations(annotations, res_folder / filenames.ANNOTATIONS)
    metric_path = res_folder / filenames.ANNOTATIONS
    if not independent:
        metric_path = res_folder / filenames.OUTCOMES
        write_annotations(metric_data, metric_path)
    artifacts = {
        "report": report_path,
        "metric_data": metric_path,
        "answers": res_folder / filenames.ANSWERS,
        "annotations": res_folder / filenames.ANNOTATIONS,
    }
    if reference_scores is not None:
        artifacts["reference_battles"] = res_folder / "reference-battles.parquet"
        write_annotations(reference_scores, artifacts["reference_battles"])
    if reference_annotations is not None:
        artifacts["reference_annotations"] = (
            res_folder / "reference-annotations.parquet"
        )
        write_annotations(reference_annotations, artifacts["reference_annotations"])
    if reference_outcomes is not None:
        artifacts["reference_outcomes"] = res_folder / "reference-outcomes.parquet"
        write_annotations(reference_outcomes, artifacts["reference_outcomes"])
    manifest = finish_evaluation(
        res_folder,
        report,
        model=cfg.model.name,
        artifacts=artifacts,
    )
    return manifest if output_dir is not None else result
