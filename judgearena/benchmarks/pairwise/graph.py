"""Select graph comparisons and pair candidate answers with saved opponents."""

from __future__ import annotations

import hashlib
import json
from typing import TYPE_CHECKING, Literal, cast

import numpy as np
import pandas as pd

from judgearena.battles import swap_comparison_slots
from judgearena.benchmarks.pairwise.comparisons import (
    assemble_comparisons,
    conversation_comparisons,
    select_rows,
)
from judgearena.tasks.schema import NoBaseline, RecordedOpponents

if TYPE_CHECKING:
    from judgearena.artifacts.prepared import LabelSource
    from judgearena.benchmarks.elo.scoring import RatingMetrics
    from judgearena.config import RunConfig, SamplingArgs
    from judgearena.datasets.data import CompletionData


def validate_graph_task(protocol):
    """Graph preparation supplies opponents rather than a task baseline."""
    if protocol.runner != "pairwise":
        raise ValueError(
            "Graph releases require a task that can generate and compare answers"
        )
    if protocol.baseline is not None and not isinstance(
        protocol.baseline, (RecordedOpponents, NoBaseline)
    ):
        raise ValueError(
            "A supplied opponent panel requires baseline.strategy recorded_opponents or none"
        )


def prepare_candidate_comparisons(
    panel: pd.DataFrame,
    answers: pd.DataFrame,
    *,
    rng: np.random.Generator | None,
    turns: Literal["all", "last"] | tuple[int, ...] | None = None,
) -> tuple[pd.DataFrame, pd.Series | None]:
    """Pair answers indexed by instruction ID with the panel's slot-B opponents.

    Use the saved candidate_slot when present, otherwise draw sides with rng
    or keep the candidate in slot A. Turn expansion also returns routing IDs.
    """
    answers = answers.reindex(panel["instruction_index"]).set_axis(panel.index)
    opponents = panel.filter(regex="_b$").rename(columns=lambda c: c[:-2])
    comparisons = assemble_comparisons(
        panel.drop(columns="candidate_slot", errors="ignore"), answers, opponents
    )
    comparisons = comparisons.assign(
        instruction_id=panel.get(
            "instruction_id", panel["instruction_index"].astype(str)
        ),
        cache_orientation="direct",
        question_id=panel.get("question_id", panel["instruction_index"]),
        source="llm-judge",
    )
    if rng is not None or "candidate_slot" in panel:
        candidate_is_a = (
            panel.candidate_slot.eq("a")
            if "candidate_slot" in panel
            else rng.choice([True, False], size=len(panel))
        )
        comparisons["cache_orientation"] = np.where(
            candidate_is_a, "direct", "reversed"
        )
        comparisons = swap_comparison_slots(comparisons, ~candidate_is_a)
    comparisons = conversation_comparisons(comparisons, turns)
    source_ids = (
        cast(pd.Series, comparisons["source_instruction_index"])
        if turns is not None
        else None
    )
    return comparisons, source_ids


def _sample_fingerprint(sampled: pd.DataFrame) -> str:
    rows = [
        {
            "index": int(index) if isinstance(index, int | np.integer) else str(index),
            "question_id": str(row.get("question_id", row.get("instruction_index"))),
            "model_a": str(row["model_a"]),
            "model_b": str(row["model_b"]),
        }
        for index, row in sampled.iterrows()
    ]
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()


def _sampling_metadata(
    sampled: pd.DataFrame, sampling: SamplingArgs, seed: int
) -> dict[str, object]:
    if sampling.method == "first":
        return {"sampling_mode": "head"}
    return {
        "sampling_mode": "seeded_random",
        "random_seed": seed,
        "requested_rows": sampling.limit,
        "sampled_rows": len(sampled),
        "sampled_original_indices": [
            int(index) if isinstance(index, int | np.integer) else str(index)
            for index in sampled.index
        ],
        "sampled_question_ids": [
            str(value)
            for value in sampled[
                "question_id" if "question_id" in sampled else "instruction_index"
            ].tolist()
        ],
        "sample_fingerprint": _sample_fingerprint(sampled),
    }


def select_recorded_opponents(
    cfg: RunConfig, battles: pd.DataFrame, *, rng: np.random.Generator
) -> pd.DataFrame:
    """Sample recorded battles and add the opponent_slot and opponent_model drawn by rng."""
    protocol = cfg.resolved_protocol
    assert protocol.runner == "pairwise"
    battles = select_rows(
        battles,
        cfg.run.sampling,
        seed=cfg.run.seed,
        limit_by=protocol.limit_by,
    )
    opponent_is_a = rng.choice([True, False], size=len(battles))
    return battles.assign(
        opponent_slot=np.where(opponent_is_a, "a", "b"),
        opponent_model=battles.model_a.where(opponent_is_a, battles.model_b),
    )


def opponent_panel(rows: pd.DataFrame) -> pd.DataFrame:
    """Put the selected saved answer and its side-specific metadata in slot B."""
    panel = swap_comparison_slots(rows, rows.opponent_slot.eq("a"))
    return panel.drop(
        columns=[*panel.filter(regex="_a$"), "opponent_slot", "opponent_model"]
    )


def recorded_battles(cfg: RunConfig, data: CompletionData) -> pd.DataFrame:
    """Keep usable recorded battles and attach split groups when a metric requests them."""
    from judgearena.datasets.data import PreferenceData

    if not isinstance(data, PreferenceData):
        raise ValueError("Recorded opponents require PreferenceData")
    battles = data.battles
    valid = battles.model_a.ne(battles.model_b)
    for column in ("instruction", "model_a", "model_b", "completion_a", "completion_b"):
        valid &= battles[column].map(lambda x: isinstance(x, str) and bool(x.strip()))
    battles = battles.loc[valid]
    if "split_group" not in battles and any(
        request.parameters.get("bootstrap_group") == "split_group"
        for request in cfg.resolved_protocol.scoring.metrics
    ):
        return battles.assign(split_group=comparison_groups(battles))
    return battles


def prepare_recorded_opponents(
    cfg: RunConfig, battles: pd.DataFrame, *, rng: np.random.Generator
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Return a slot-B opponent panel and sampling metadata for the run report."""
    battles = select_recorded_opponents(cfg, battles, rng=rng)
    metadata = _sampling_metadata(battles, cfg.run.sampling, cfg.run.seed)
    return opponent_panel(battles.reset_index(drop=True)), metadata


def recorded_references(battles: pd.DataFrame) -> pd.DataFrame:
    """Keep labels on the original pairs, independently of the candidate panel."""
    references = battles.drop(columns=["pref", "pref_hard"], errors="ignore").copy()
    if "reference_pref" not in references:
        references["reference_pref"] = float("nan")
    references = references.loc[references.reference_pref.notna()].copy()
    references["evaluation_model"] = None
    return references


def comparison_groups(frame: pd.DataFrame) -> pd.Series:
    """Return a group ID per input row, linking shared sessions or prompt text transitively."""
    parents = list(range(len(frame)))

    def root(i: int) -> int:
        """Find the shared group for a row and shorten its lookup path."""
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    for column in ("session", "instruction"):
        if column not in frame:
            continue
        seen = {}
        for i, value in enumerate(frame[column]):
            if pd.isna(value):
                if column == "session":
                    continue
                raise ValueError(f"Missing {column} for split grouping")
            if value in seen:
                parents[root(i)] = root(seen[value])
            else:
                seen[value] = i
    return pd.Series([root(i) for i in range(len(frame))], index=frame.index)


def prepare_reference_panel(
    cfg: RunConfig,
    data: CompletionData,
    *,
    labels: LabelSource,
    max_reference_comparisons: int | None,
    ratings: RatingMetrics,
    rng: np.random.Generator | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return historical rating rows and the submission's sampled opponent panel.

    Human labels require reference preferences. The optional cap and rating
    metrics' support requirements apply to the historical rows. The panel
    records each chosen opponent and candidate side using rng or the run seed.
    """
    from judgearena.benchmarks.elo.rating import eligible_reference_battles

    battles = recorded_battles(cfg, data)
    references = battles
    if labels == "human":
        labeled = (
            battles.reference_pref.between(0, 1)
            if "reference_pref" in battles
            else pd.Series(False, index=battles.index)
        )
        references = battles.loc[labeled]
    if ratings and references.empty:
        raise ValueError("Frozen ratings require usable reference battles")
    cap = max_reference_comparisons
    if cap is not None and len(references) > cap:
        references = references.sample(n=cap, random_state=cfg.run.seed).sort_index()
    if ratings:
        references = eligible_reference_battles(references, ratings, labels=labels)
    if rng is None:
        rng = np.random.default_rng(cfg.run.seed)
    panel = select_recorded_opponents(cfg, battles, rng=rng)
    # Freeze the same candidate orientations the ordinary runner draws after selection.
    panel["candidate_slot"] = np.where(
        rng.choice([True, False], size=len(panel)), "a", "b"
    )
    return references, panel


def scoring_reference_rows(battles: pd.DataFrame) -> pd.DataFrame:
    """Keep reference labels and metadata without retaining transcripts in scoring inputs."""
    return battles.drop(
        columns=[
            "instruction",
            "user_turns",
            "messages",
            "completion_a",
            "completion_b",
            "messages_a",
            "messages_b",
            "conversation_a",
            "conversation_b",
        ],
        errors="ignore",
    )
