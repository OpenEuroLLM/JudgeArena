"""Select evaluation inputs before generating any candidate answers."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

from judgearena.benchmarks.pairwise.comparisons import prepare_completion_inputs
from judgearena.benchmarks.pairwise.graph import (
    recorded_battles,
    sampling_metadata,
    select_recorded_opponents,
    validate_graph_task,
)
from judgearena.datasets import resolve_dataset_filters
from judgearena.datasets.data import CompletionData, PreferenceData
from judgearena.tasks.schema import RecordedOpponents

if TYPE_CHECKING:
    from judgearena.benchmarks.pairwise.baselines import BaselinePlan
    from judgearena.config import RunConfig


@dataclass(frozen=True)
class SelectedInputs:
    """One row per selected prompt, with optional opponents and scoring history.

    A recorded panel keeps both original answers and the selected opponent slot.
    A supplied panel already has the opponent in slot B.
    The instruction_index can repeat when several battles share a prompt.
    """

    instructions: pd.DataFrame
    baseline_plan: BaselinePlan | None = None
    recorded_panel: pd.DataFrame | None = None
    supplied_panel: pd.DataFrame | None = None
    history: pd.DataFrame | None = None
    sampling_metadata: dict[str, object] | None = None

    @cached_property
    def reference_models(self) -> list[str]:
        """Named baselines take precedence. A recorded pool may exceed the panel."""
        if self.baseline_plan is not None:
            return self.baseline_plan.unique_models
        if self.history is not None:
            return sorted(set(self.history.model_a) | set(self.history.model_b))
        if self.supplied_panel is not None:
            return sorted(self.supplied_panel.model_b.unique())
        if self.recorded_panel is not None:
            return sorted(self.recorded_panel.opponent_model.unique())
        return []


def select_inputs(
    cfg: RunConfig,
    data: CompletionData,
    rng: np.random.Generator,
    *,
    baseline_plan: BaselinePlan | None = None,
    opponent_panel: pd.DataFrame | None = None,
    max_reference_comparisons: int | None = None,
) -> tuple[CompletionData, SelectedInputs]:
    """Filter task data and select prompts and opponents for a run or a release."""
    protocol = cfg.resolved_protocol
    sample_opponents = (
        isinstance(protocol.baseline, RecordedOpponents)
        and cfg.model.baseline is None
        and baseline_plan is None
        and opponent_panel is None
    )
    if max_reference_comparisons is not None and not sample_opponents:
        raise ValueError(
            "max_reference_comparisons requires task-provided recorded battles"
        )
    if opponent_panel is None or isinstance(data, PreferenceData):
        data = data.select(resolve_dataset_filters(cfg.resolved_task, cfg.run.filters))
    history = (
        recorded_battles(data)
        if protocol.runner == "pairwise" and isinstance(data, PreferenceData)
        else None
    )
    if opponent_panel is not None:
        validate_graph_task(protocol)
        if cfg.model.baseline is not None or baseline_plan is not None:
            raise ValueError(
                "Choose either model.baseline or a supplied opponent panel."
            )
        if "model_a" in opponent_panel or not {
            "model_b",
            "completion_b",
            "instruction_index",
        } <= set(opponent_panel):
            raise ValueError(
                "Each panel row must supply instruction_index, model_b and completion_b for one opponent."
            )
        instructions = data.instructions.loc[opponent_panel.instruction_index.unique()]
        return data, SelectedInputs(
            instructions, supplied_panel=opponent_panel, history=history
        )

    if sample_opponents:
        if history is None:
            raise ValueError("Recorded opponents require PreferenceData")
        panel = select_recorded_opponents(cfg, history, rng=rng)
        # Cap the scoring pool independently of the panel and calibration draws.
        if (
            max_reference_comparisons is not None
            and len(history) > max_reference_comparisons
        ):
            history = history.sample(
                n=max_reference_comparisons, random_state=cfg.run.seed
            ).sort_index()
        return data, SelectedInputs(
            data.instructions.loc[panel.instruction_index.unique()],
            recorded_panel=panel.reset_index(drop=True),
            history=history,
            sampling_metadata=sampling_metadata(panel, cfg.run.sampling, cfg.run.seed),
        )

    instructions, plan = prepare_completion_inputs(
        cfg, data.instructions, baseline_plan=baseline_plan
    )
    return data, SelectedInputs(instructions, baseline_plan=plan, history=history)
