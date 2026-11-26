"""Release settings kept separate from the existing evaluation configuration."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LeaderboardSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str = Field(min_length=1)
    labels: Literal["human", "judge"] = "human"
    max_reference_comparisons: int | None = Field(default=None, gt=0)


def configured_metrics(cfg):
    """Validate the ordinary metric requests used by a release."""
    from judgearena.benchmarks.elo.scoring import (
        BradleyTerryMetric,
        configure_frozen_metrics,
    )
    from judgearena.benchmarks.scoring import build_metrics

    configured = build_metrics(cfg.resolved_task.spec.protocol.scoring.metrics)
    for _, metric in configured:
        if isinstance(metric, Exception):
            raise metric
    if not configured:
        raise ValueError("A leaderboard requires at least one metric")
    ratings = []
    observed = []
    for request, metric in configure_frozen_metrics(cfg, configured):
        if isinstance(metric, BradleyTerryMetric):
            ratings.append((request.name or request.metric, metric))
        else:
            observed.append((request, metric))
    return ratings, observed
