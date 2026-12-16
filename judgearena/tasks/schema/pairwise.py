"""Schema for the shared text and conversation pairwise evaluation protocol."""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import Field, model_validator

from judgearena.prompts.spec import JudgePromptSpec
from judgearena.tasks.schema.base import StrictFrozenModel
from judgearena.tasks.schema.baselines import (
    BaselineSpec,
    NoBaseline,
)
from judgearena.tasks.schema.metrics import ScoringSpec


class SingleTurnGeneration(StrictFrozenModel):
    """Generate one answer from instruction text or adapter-supplied messages.

    provided_messages uses each row's role/content history without appending
    generated answers to other rows. instruction_id optionally sets its cache ID.
    """

    mode: Literal["single_turn_chat", "base_completion", "provided_messages"]
    default_temperature: float | None = Field(default=None, ge=0)
    default_max_out_tokens: int | None = Field(default=None, gt=0)
    default_truncate_input: bool = True
    """Whether generation uses the default input cap when none is specified."""


class MultiTurnGeneration(StrictFrozenModel):
    mode: Literal["multi_turn_chat"]
    system_prompt: str | None = None
    fallback_temperature: float = Field(default=0.0, ge=0, allow_inf_nan=False)
    category_temperatures: dict[str, float] = Field(default_factory=dict)
    default_max_out_tokens: int | None = Field(default=None, gt=0)
    default_seed: int | None = None

    @model_validator(mode="after")
    def _validate_temperatures(self) -> MultiTurnGeneration:
        invalid = {
            category: temperature
            for category, temperature in self.category_temperatures.items()
            if not category or temperature < 0
        }
        if invalid:
            raise ValueError(
                f"category temperatures require names and non-negative values: {invalid}"
            )
        return self


SwapMode = Literal["fixed", "both", "random", "provided"]


class JudgeSpec(StrictFrozenModel):
    """Prompt selection and model defaults shared by judging protocols."""

    prompt_options: dict[str, Any] = Field(default_factory=dict)
    use_default_engine_kwargs: bool = True
    default_prompt_preset: str | None = Field(default=None, min_length=1)
    prompt: JudgePromptSpec | None = None
    default_temperature: float | None = None
    default_max_out_tokens: int | None = Field(default=None, gt=0)
    default_response_format: Literal["json_object"] | None = None
    default_top_logprobs: int | None = Field(default=None, gt=0)
    category_prompts: dict[str, str | JudgePromptSpec] = Field(default_factory=dict)
    """Per-category prompt presets overriding ``default_prompt_preset`` (e.g. the
    Arena-Hard v2.0 creative-writing judge prompt)."""

    @model_validator(mode="after")
    def _require_prompt(self):
        if self.prompt is None and self.default_prompt_preset is None:
            raise ValueError("A judge requires prompt or default_prompt_preset.")
        return self


class PairwiseJudgeSpec(JudgeSpec):
    annotate_references: bool = False
    """Judge recorded reference comparisons in addition to candidate comparisons."""

    preference_temperature: float | None = Field(default=None, allow_inf_nan=False)
    """Optional PairScore outcome conversion; unset retains the parser's temperature."""

    calibrate_temperature: bool | None = None
    """Fit PairScore conversion against reference preferences; None uses legacy defaults."""
    calibration_size: int | None = Field(default=None, gt=0)
    calibration_min_battles: int = Field(default=500, ge=0)
    """Minimum appearances per reference model in the calibration pool."""

    score_temperature: float = Field(default=0.3, gt=0, allow_inf_nan=False)
    """Multiplier on independent score differences when converting them to preferences."""
    minimum_score_by: tuple[str, ...] = ()
    """Group candidate scores by these metadata columns before comparing minima."""
    turns: Literal["all", "last"] | tuple[Annotated[int, Field(gt=0)], ...] | None = (
        None
    )
    """Select conversation prefixes; None judges each prepared example intact."""
    default_swap_mode: SwapMode = "fixed"

    @model_validator(mode="after")
    def _require_individual_reference_outcomes(self):
        if self.annotate_references and self.minimum_score_by:
            raise ValueError(
                "Reference annotation requires individual battle outcomes; "
                "minimum_score_by groups multiple battles."
            )
        return self


class PairwiseProtocol(StrictFrozenModel):
    """Task-owned generation, baseline, judging, and scoring behavior."""

    runner: Literal["pairwise"]
    evaluate: Literal["model", "judge"] = "model"
    limit_by: str | None = Field(default=None, min_length=1)
    """Count complete groups in this column when applying the run sampling limit."""
    generation: SingleTurnGeneration | MultiTurnGeneration | None = None
    baseline: BaselineSpec | None = None
    judge: PairwiseJudgeSpec
    scoring: ScoringSpec

    @model_validator(mode="after")
    def _validate_judge_evaluation(self):
        if self.evaluate == "judge":
            if self.judge.calibrate_temperature:
                raise ValueError(
                    "calibrate_temperature requires a separate calibration pool."
                )
            if self.judge.annotate_references:
                raise ValueError(
                    "annotate_references is redundant when evaluating a judge."
                )
            if self.judge.minimum_score_by:
                raise ValueError(
                    "minimum_score_by discards the original reference labels."
                )
        return self


class CheckerSpec(StrictFrozenModel):
    """A task-local Python judge for prepared single-answer samples."""

    checker: str = Field(min_length=1)


class SingleAnswerProtocol(StrictFrozenModel):
    """Annotate each answer independently; metrics consume the parsed evidence."""

    runner: Literal["single_answer"]
    evaluate: Literal["model", "judge"] = "model"
    limit_by: str | None = Field(default=None, min_length=1)
    generation: SingleTurnGeneration | MultiTurnGeneration | None = None
    baseline: NoBaseline = NoBaseline(strategy="none")
    judge: JudgeSpec | CheckerSpec
    scoring: ScoringSpec = ScoringSpec()
