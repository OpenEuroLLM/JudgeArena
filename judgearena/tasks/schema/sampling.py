"""Sampling defaults shared by task definitions and run overrides."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SamplingArgs(BaseModel):
    """Select instructions or recorded battle rows after filtering."""

    model_config = ConfigDict(extra="forbid")
    method: Literal["first", "random"] = "first"
    limit: int | None = Field(default=None, gt=0)
    minimum_comparisons: int = Field(default=1, ge=1)
    """Minimum historical appearances per model before sampling recorded opponents."""
    group_by: str | None = Field(default=None, min_length=1)
    per_group: int | None = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _validate_sampling(self):
        if (self.group_by is None) != (self.per_group is None):
            raise ValueError(
                "run.sampling.group_by and per_group must be set together."
            )
        if self.method == "random" and (
            self.limit is None or self.per_group is not None
        ):
            raise ValueError(
                "Random sampling requires a limit and does not accept per_group."
            )
        return self


class ModelQuota(BaseModel):
    """Sample a connected panel with a minimum number of votes per model."""

    model_config = ConfigDict(extra="forbid")
    method: Literal["model_quota"]
    top_models: int = Field(default=20, ge=2)
    battles_per_model: int = Field(default=50, gt=0)


SamplingSpec = SamplingArgs | ModelQuota
