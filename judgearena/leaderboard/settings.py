"""Release settings kept separate from the existing evaluation configuration."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LeaderboardSettings(BaseModel):
    """Identify the release and choose the label source and sampling cap for recorded battles."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    labels: Literal["human", "judge"] = "human"
    max_reference_comparisons: int | None = Field(default=None, gt=0)
