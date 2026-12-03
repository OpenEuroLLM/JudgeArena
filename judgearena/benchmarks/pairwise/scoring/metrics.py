"""Reusable metric functions for canonical pairwise battles."""

from __future__ import annotations

import math
import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression

from judgearena.battles import focal_battles as _pairwise_view
from judgearena.battles import preference_values
from judgearena.prompts.parsing import score_preference
from judgearena.utils.eval import compute_pref_summary

BOOTSTRAP_ROUNDS = 1000
BOOTSTRAP_SEED = 0
CONFIDENCE_LEVEL = 0.95


def _preferences(battles: pd.DataFrame, column: str = "pref") -> pd.Series:
    if column not in battles:
        raise ValueError(f"Pairwise metrics require a {column!r} column.")
    return preference_values(battles[column])


def _format_winrate(value: object) -> str:
    if value is None or pd.isna(value):
        return "unavailable"
    return f"{float(value):.2%}"


@dataclass(frozen=True, kw_only=True)
class PairwiseWinRateMetric:
    """Configured candidate win-rate calculation."""

    reference_pref_col: str = "reference_pref"

    def calculate(
        self, battles: pd.DataFrame, *, historical_battles: pd.DataFrame | None = None
    ) -> dict[str, object]:
        pref_col = "pref"
        if historical_battles is not None:
            battles = historical_battles
            pref_col = self.reference_pref_col
        frame = _pairwise_view(battles, pref_col=pref_col)
        preferences = _preferences(frame, pref_col)
        return compute_pref_summary(preferences).to_dict()

    @staticmethod
    def render(result: dict[str, object]) -> str:
        return (
            f"pairwise_win_rate: {_format_winrate(result['winrate'])} "
            f"({result['num_wins']} wins, {result['num_losses']} losses, "
            f"{result['num_ties']} ties, {result['num_missing']} missing)"
        )


def collapse_pairwise_battles(battles: pd.DataFrame) -> pd.DataFrame:
    """Collapse answer-order judgments into one row per physical battle."""
    frame = _pairwise_view(battles).copy()
    required = {
        "instruction_index",
        "model",
        "baseline",
        "completion_model",
        "completion_baseline",
        "pref",
        "orientation",
    }
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"Length control requires battle columns: {missing}.")

    frame["pref"] = _preferences(frame)
    if frame.empty:
        frame["n_judgments"] = pd.Series(dtype="int64")
        frame["n_parsed"] = pd.Series(dtype="int64")
        return frame
    keys = ["instruction_index", "model", "baseline"]
    if "category" in frame:
        keys.append("category")
    grouped = frame.groupby(keys, sort=False, dropna=False)
    if any(group["orientation"].duplicated().any() for _, group in grouped):
        raise ValueError("A physical battle contains duplicate orientations.")

    orientations = set(frame["orientation"])
    allowed = {"single", "direct", "reversed"}
    if not orientations <= allowed:
        raise ValueError(
            f"Unknown battle orientations: {sorted(orientations - allowed)}."
        )
    if orientations == {"single"}:
        expected = {"single"}
    elif orientations == {"direct", "reversed"}:
        expected = {"direct", "reversed"}
    else:
        raise ValueError(
            "Battles require one single orientation or complete direct/reversed pairs."
        )
    rows: list[dict[str, object]] = []
    for _, group in frame.groupby(keys, sort=False, dropna=False):
        group_orientations = group["orientation"].tolist()
        if set(group_orientations) != expected:
            raise ValueError(
                "Every physical battle must contain the expected orientations."
            )
        for column in ("completion_model", "completion_baseline"):
            values = group[column].tolist()
            if any(not isinstance(value, str) for value in values):
                raise ValueError("Length control requires string completions.")
            if len(set(values)) != 1:
                raise ValueError(
                    "A physical battle has different completions across orientations."
                )

        parsed = group["pref"].dropna()
        row = group.iloc[0].to_dict()
        row["pref"] = float(parsed.mean()) if len(parsed) else float("nan")
        row["n_judgments"] = len(group)
        row["n_parsed"] = len(parsed)
        rows.append(row)

    return pd.DataFrame(rows)


def _has_separation(x: np.ndarray, outcomes: np.ndarray) -> bool:
    positive = x[outcomes > 0]
    negative = x[outcomes < 1]
    if not len(positive) or not len(negative):
        return True
    return bool(positive.max() <= negative.min() or negative.max() <= positive.min())


def _fit_length_model(
    length_difference: np.ndarray, outcomes: np.ndarray
) -> tuple[float, float]:
    scale = float(np.std(length_difference, ddof=1))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Response length differences have no sample variance.")
    x = np.asarray(length_difference / scale, dtype="float64")
    y = np.asarray(outcomes, dtype="float64")
    if _has_separation(x, y):
        raise ValueError("Length-controlled logistic regression is separated.")

    design = np.repeat(x.reshape(-1, 1), 2, axis=0)
    labels = np.tile([0, 1], len(y))
    weights = np.column_stack((1 - y, y)).ravel()
    model = LogisticRegression(
        fit_intercept=True, C=np.inf, solver="lbfgs", max_iter=1000, tol=1e-10
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(design, labels, sample_weight=weights)
    intercept = float(model.intercept_[0])
    coefficient = float(model.coef_[0, 0])
    if not math.isfinite(intercept) or not math.isfinite(coefficient):
        raise ValueError("Length-controlled logistic regression did not converge.")
    return intercept, coefficient


def _sigmoid(value: float) -> float:
    return 1 / (1 + math.exp(-max(min(value, 709), -709)))


def _bootstrap_interval(
    length_difference: np.ndarray, outcomes: np.ndarray
) -> list[float] | None:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    scores: list[float] = []
    for _ in range(BOOTSTRAP_ROUNDS):
        sample = rng.integers(0, len(outcomes), size=len(outcomes))
        try:
            intercept, _ = _fit_length_model(
                length_difference[sample], outcomes[sample]
            )
        except (ValueError, ConvergenceWarning):
            continue
        scores.append(_sigmoid(intercept))
    if len(scores) < 0.95 * BOOTSTRAP_ROUNDS:
        return None
    alpha = (1 - CONFIDENCE_LEVEL) / 2
    low, high = np.quantile(scores, [alpha, 1 - alpha])
    return [float(low), float(high)]


@dataclass(frozen=True, kw_only=True)
class LengthControlledWinrateMetric:
    """Configured equal-length candidate win-rate calculation."""

    def calculate(self, battles: pd.DataFrame) -> dict[str, object]:
        collapsed = collapse_pairwise_battles(battles)
        result: dict[str, object] = {
            "num_pairs": len(collapsed),
            "num_scored": int(
                (
                    collapsed["pref"].notna()
                    & (collapsed["n_parsed"] == collapsed["n_judgments"])
                ).sum()
            ),
        }
        if collapsed.empty:
            return {**result, "winrate": None}
        if collapsed["model"].nunique(dropna=False) != 1:
            raise ValueError("Length control requires exactly one evaluation model.")
        if collapsed["baseline"].nunique(dropna=False) != 1:
            raise ValueError("Length control requires exactly one baseline model.")

        complete = collapsed.loc[
            collapsed["pref"].notna()
            & (collapsed["n_parsed"] == collapsed["n_judgments"])
        ]
        if len(complete) < 3:
            return {**result, "winrate": None}

        length_difference = np.array(
            [
                len(candidate) - len(baseline)
                for candidate, baseline in zip(
                    complete["completion_model"],
                    complete["completion_baseline"],
                    strict=True,
                )
            ],
            dtype="float64",
        )
        outcomes = 1 - complete["pref"].to_numpy(dtype="float64")
        result["equal_length_extrapolation"] = not (
            length_difference.min() <= 0 <= length_difference.max()
        )
        try:
            intercept, _ = _fit_length_model(length_difference, outcomes)
        except (ValueError, ConvergenceWarning):
            return {**result, "winrate": None}

        result.update(
            {
                "winrate": _sigmoid(intercept),
                "confidence_interval": _bootstrap_interval(length_difference, outcomes),
            }
        )
        return result

    @staticmethod
    def render(result: dict[str, object]) -> str:
        line = (
            "length_controlled_winrate: "
            f"{_format_winrate(result['winrate'])} "
            f"({result['num_scored']}/{result['num_pairs']} scored pairs)"
        )
        interval = result.get("confidence_interval")
        if interval is not None:
            line += f" [{interval[0]:.2%}, {interval[1]:.2%}]"
        return line


def score_outcomes(
    scores: pd.DataFrame, *, minimum_by: tuple[str, ...] = (), temperature: float = 0.3
) -> pd.DataFrame:
    """Compare scalar candidate scores, optionally after taking each group's minima.

    Grouped outcomes retain the grouping columns and model identities. Missing
    scores follow pandas minimum semantics; wholly unscored groups stay missing.
    """
    frame = scores.copy()
    if minimum_by:
        keys = list(dict.fromkeys([*minimum_by, "model_a", "model_b"]))
        frame = frame.groupby(keys, as_index=False)[["score_A", "score_B"]].min()
        frame["instruction_index"] = frame.index
    frame["pref"] = [
        score_preference(a, b, temperature=temperature)
        for a, b in zip(frame["score_A"], frame["score_B"], strict=True)
    ]
    return frame


@dataclass(frozen=True, kw_only=True)
class AbsoluteScoreMetric:
    """Average candidate scores, optionally weighting each metadata group equally."""

    macro_by: str | None = None

    def calculate(self, battles: pd.DataFrame) -> dict[str, object]:
        if {"score_A", "score_B"} <= set(battles):
            scores = battles[["score_A", "score_B"]]
        else:
            scores = pd.DataFrame(
                [
                    parsed.get("scores", {}) if isinstance(parsed, dict) else {}
                    for parsed in battles["parsed"]
                ],
                index=battles.index,
            ).reindex(columns=["A", "B"])
            swapped = battles.get(
                "swapped", pd.Series(False, index=battles.index)
            ).fillna(False)
            if {"evaluation_model", "model_b"} <= set(battles):
                candidate_in_b = battles.evaluation_model.notna() & battles.model_b.eq(
                    battles.evaluation_model
                )
                swapped = swapped ^ candidate_in_b.fillna(False)
            scores.loc[swapped, ["A", "B"]] = scores.loc[swapped, ["B", "A"]].to_numpy()
            scores = scores.rename(columns={"A": "score_A", "B": "score_B"})
        num_scored = scores.notna().sum()
        if self.macro_by is not None:
            scores = scores.groupby(battles[self.macro_by]).mean()
        means = scores.mean()
        return {
            "model_A_score": float(means["score_A"])
            if pd.notna(means["score_A"])
            else None,
            "model_B_score": float(means["score_B"])
            if pd.notna(means["score_B"])
            else None,
            "num_comparisons": len(battles),
            "num_scored_A": int(num_scored["score_A"]),
            "num_scored_B": int(num_scored["score_B"]),
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        return (
            "Absolute score: "
            f"Model A={result['model_A_score']}, Model B={result['model_B_score']}"
        )
