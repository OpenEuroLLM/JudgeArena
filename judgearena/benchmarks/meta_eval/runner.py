"""Score a judge against reference-labeled comparisons."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from judgearena.artifacts import (
    filenames,
    prepare_run_directory,
    read_metric_data,
    run_logging,
    safe_filename,
    write_annotations,
    write_run_metadata_safely,
)
from judgearena.artifacts.evaluation import finish_evaluation
from judgearena.benchmarks.execution import build_judge
from judgearena.benchmarks.meta_eval.annotate import (
    prepare_reference_comparisons,
    reference_scoring_battles,
)
from judgearena.benchmarks.meta_eval.sampling import (
    MetaEvalSamplingError,
    sample_battles_per_model,
    select_top_models,
)
from judgearena.benchmarks.pairwise.comparisons import select_reference_battles
from judgearena.benchmarks.pairwise.judging import prepare_pairwise_judging
from judgearena.benchmarks.scoring import build_metrics, calculate_metrics
from judgearena.datasets import load_task_data, resolve_dataset_filters
from judgearena.datasets.data import CompletionData, PreferenceData
from judgearena.evaluate import resolve_run_judge_prompt
from judgearena.log import get_logger
from judgearena.reports import MetaEvalReport
from judgearena.tasks.schema import MetaEvalProtocol, ResolvedTaskSpec

if TYPE_CHECKING:
    from judgearena.config import RunConfig

logger = get_logger(__name__)


def _prepare_arena_battles(data: CompletionData, *, task: str) -> pd.DataFrame:
    """Select reference comparisons and retain physical battle identities."""
    if not isinstance(data, PreferenceData):
        raise MetaEvalSamplingError(
            "Meta-evaluation requires PreferenceData with reference preferences."
        )
    battles = select_reference_battles(data.battles)
    battles = battles.loc[battles["model_a"] != battles["model_b"]]
    if battles.empty:
        raise MetaEvalSamplingError(
            f"Task {task!r} has no selected battles between different models."
        )
    return battles.reset_index(drop=True)


@dataclass
class PreparedMetaEval:
    """Reference models and language filters, their scoring pool, and rows to judge.

    Each sample row is identified by battle_id in reference_pool. Sample order
    fixes the order in which a judge receives the comparisons.
    """

    models: list[str]
    reference_pool: pd.DataFrame
    sample: pd.DataFrame
    languages: list[str]

    def save(self, directory: Path) -> None:
        """Write the reference pool and ordered selection into an existing directory."""
        write_annotations(self.reference_pool, directory / filenames.REFERENCE_POOL)
        # Ranking metrics use the whole pool; the judge sees only these ordered IDs.
        selection = dict(
            models=self.models,
            languages=self.languages,
            battle_ids=self.sample.battle_id.astype(str).tolist(),
        )
        (directory / filenames.SELECTION).write_text(json.dumps(selection) + "\n")

    @classmethod
    def load(cls, directory: Path) -> PreparedMetaEval:
        """Restore a saved pool and select its sample in the recorded order."""
        pool = read_metric_data(directory / filenames.REFERENCE_POOL)
        selection = json.loads((directory / filenames.SELECTION).read_text())
        sample = pool.set_index(pool.battle_id.astype(str)).loc[selection["battle_ids"]]
        return cls(
            selection["models"],
            pool,
            sample.reset_index(drop=True),
            selection["languages"],
        )


def prepare_meta_eval(
    cfg: RunConfig, data: CompletionData | None = None
) -> PreparedMetaEval:
    """Filter supplied or task-loaded battles using the run's meta-evaluation settings.

    Return the top models' reference pool and a seeded sample to send to the judge.
    """
    task = cfg.resolved_task
    assert task is not None
    if not isinstance(task.spec.protocol, MetaEvalProtocol) or cfg.meta_eval is None:
        raise ValueError(f"Task {cfg.task!r} requires meta-eval settings.")
    if task.spec.protocol.judge.minimum_score_by:
        raise ValueError(
            "Meta-evaluation requires outcomes for the original reference comparisons; "
            "minimum_score_by discards their reference labels."
        )
    filters = resolve_dataset_filters(
        task,
        cfg.run.filters,
        {"lang": cfg.meta_eval.languages} if cfg.meta_eval.languages else {},
    )
    data = (data if data is not None else load_task_data(task)).select(filters)
    battles = _prepare_arena_battles(data, task=cfg.task)
    models, pool = select_top_models(battles, top_models=cfg.meta_eval.top_models)
    sample = sample_battles_per_model(
        pool,
        models,
        battles_per_model=cfg.meta_eval.battles_per_model,
        seed=cfg.run.seed,
    )
    return PreparedMetaEval(models, pool, sample, filters.get("lang", []))


def save_meta_inputs(
    cfg: RunConfig,
    directory: Path,
    *,
    data: CompletionData | None = None,
    **options: object,
) -> tuple[RunConfig, dict[str, object]]:
    """Save the configured battle selection and return the config and manifest fields.

    Supply labeled data for a custom dataset. Meta-evaluation reads sampling
    settings from cfg and rejects extra release options.
    """
    if options:
        raise ValueError(
            "Meta-evaluation uses its own labeled battles and sampling settings"
        )
    if not build_metrics(cfg.resolved_protocol.scoring.metrics, strict=True):
        raise ValueError("A leaderboard requires at least one metric")
    prepare_meta_eval(cfg, data).save(directory)
    return cfg, {"input": "meta_eval", "rating_metrics": [], "model_names": []}


def read_meta_inputs(
    directory: str | Path,
    manifest: Mapping[str, object],
    *,
    cfg: RunConfig | None = None,
    model_outputs: pd.DataFrame | None = None,
) -> tuple[None, dict[str, PreparedMetaEval]]:
    """Return (None, runner options) with the release's existing answers and selection.

    The adapter accepts manifest and cfg for dispatch. The saved reference
    pool supplies all model outputs, so submission-provided outputs are invalid.
    """
    if model_outputs is not None:
        raise ValueError("Meta-evaluation judges the release's existing answers")
    return None, {"prepared": PreparedMetaEval.load(Path(directory))}


@run_logging()
def run_meta_eval(
    cfg: RunConfig,
    task: ResolvedTaskSpec | None = None,
    *,
    data: CompletionData | None = None,
    output_dir: str | Path | None = None,
    prepared: PreparedMetaEval | None = None,
) -> Path | dict[str, object]:
    """Judge a prepared selection or sample battles from supplied or task-loaded data.

    With an explicit output directory, return the evaluation manifest path.
    Otherwise return the report fields and the saved report path.
    """
    cfg = cfg.for_task(task)
    assert cfg.resolved_task is not None and cfg.judge.model is not None
    assert cfg.task is not None
    protocol = cfg.resolved_protocol
    run_started_at = datetime.now(UTC)
    if prepared is None:
        prepared = prepare_meta_eval(cfg, data)
    assert isinstance(protocol, MetaEvalProtocol)
    sample = prepared.sample
    metrics = build_metrics(protocol.scoring.metrics)
    resolved_prompt = resolve_run_judge_prompt(cfg.resolved_task, cfg.judge)
    logger.info(
        "Sampled %d battles among the top %d models.", len(sample), len(prepared.models)
    )
    timestamp = run_started_at.strftime("%Y%m%d_%H%M%S")
    result_name = (
        f"{safe_filename(cfg.task)}-{safe_filename(cfg.judge.model)}-"
        f"{cfg.judge.swap_mode}-{timestamp}"
    )
    result_dir = prepare_run_directory(
        cfg,
        output_dir
        if output_dir is not None
        else Path(cfg.run.result_folder) / result_name,
    )
    write_annotations(sample, result_dir / "sample.parquet")

    comparisons = prepare_reference_comparisons(sample, turns=protocol.judge.turns)
    judge_comparisons, default_temperature = prepare_pairwise_judging(
        cfg,
        resolved_prompt,
        comparisons,
        available_columns=comparisons.columns,
    )
    judge = build_judge(cfg, default_temperature=default_temperature)
    annotations, outcomes, judgment_metadata = judge_comparisons(judge, comparisons)
    write_annotations(annotations, result_dir / filenames.ANNOTATIONS)
    metric_battles = reference_scoring_battles(prepared.reference_pool, outcomes)
    write_annotations(metric_battles, result_dir / filenames.BATTLES)
    metric_results = calculate_metrics(
        metric_battles,
        metrics,
        runtime={"seed": cfg.run.seed, "references": prepared.models},
    )
    report = MetaEvalReport(
        task=cfg.task,
        arena=protocol.arena or cfg.task,
        judge_model=cfg.judge.model,
        prompt_preset=resolved_prompt.preset_name,
        languages=prepared.languages,
        top_models=prepared.models,
        n_sampled_battles=len(sample),
        swap_mode=cfg.judge.swap_mode,
        metrics=metric_results,
    )
    results = report.to_dict()
    report.render(metrics)
    result_path = report.save(result_dir / filenames.RESULTS)
    write_run_metadata_safely(
        task=cfg.resolved_task,
        output_dir=result_dir,
        entrypoint="judgearena.benchmarks.meta_eval.runner.run_meta_eval",
        run=cfg.model_dump(),
        results=results,
        input_payloads={"battle_id": sample["battle_id"].astype(str).tolist()},
        judge_system_prompt=resolved_prompt.system_prompt,
        judge_user_prompt_template=resolved_prompt.user_prompt_template,
        judge_prompt_variants=judgment_metadata["judge_prompts"],
        started_at_utc=run_started_at,
    )
    logger.info("Meta-eval results written to %s", result_dir)
    manifest = finish_evaluation(
        result_dir,
        report,
        model=cfg.judge.model,
        artifacts={
            "report": result_path,
            "metric_data": result_dir / filenames.BATTLES,
            "annotations": result_dir / filenames.ANNOTATIONS,
        },
    )
    return (
        manifest
        if output_dir is not None
        else {**results, "result_path": str(result_path)}
    )
