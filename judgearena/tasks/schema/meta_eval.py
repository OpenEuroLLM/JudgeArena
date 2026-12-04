"""Schema for judge meta-evaluation against reference labels."""

from __future__ import annotations

from typing import Literal

from judgearena.tasks.schema.base import StrictFrozenModel
from judgearena.tasks.schema.baselines import NoBaseline
from judgearena.tasks.schema.metrics import ScoringSpec
from judgearena.tasks.schema.pairwise import PairwiseJudgeSpec


class MetaEvalProtocol(StrictFrozenModel):
    """Policy for scoring a judge against reference preferences for pairs of answers."""

    runner: Literal["meta_eval"]
    baseline: NoBaseline
    judge: PairwiseJudgeSpec
    scoring: ScoringSpec
