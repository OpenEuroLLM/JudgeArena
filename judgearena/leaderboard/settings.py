"""Release settings kept separate from the existing evaluation configuration."""

from pydantic import BaseModel, ConfigDict, Field


class LeaderboardSettings(BaseModel):
    """Identify the release."""

    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
