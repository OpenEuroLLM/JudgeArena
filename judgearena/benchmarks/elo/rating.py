"""Bradley-Terry rating fits and reference scoring rows."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Literal

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import expit
from sklearn.linear_model import LogisticRegression

from judgearena.battles import hard_preferences, has_support, require_connected_pool

if TYPE_CHECKING:
    from judgearena.benchmarks.elo.scoring import BradleyTerryMetric


def resample_clusters(clusters, n, rng):
    """Yield row positions for ``n`` bootstrap draws of whole clusters."""
    for _ in range(n):
        yield np.concatenate(
            [clusters[i] for i in rng.integers(len(clusters), size=len(clusters))]
        )


def fit_bradley_terry(
    df: pd.DataFrame,
    pref_col: str = "pref",
    scale: float = 400,
    base: float = 10,
    init_rating: float = 1000,
    baseline_model: str | None = None,
    baseline_rating: float = 1000,
) -> dict[str, float]:
    """Fit Bradley-Terry ratings via weighted logistic regression."""
    df = df.dropna(subset=[pref_col])
    if df.empty:
        return {}

    grouped = (
        df.groupby(["model_a", "model_b", pref_col]).size().reset_index(name="count")
    )
    all_models = sorted(set(grouped["model_a"]) | set(grouped["model_b"]))
    models = pd.Series(np.arange(len(all_models)), index=all_models)

    model_a = grouped["model_a"].map(models).to_numpy()
    model_b = grouped["model_b"].map(models).to_numpy()
    prefs = grouped[pref_col].to_numpy(dtype=float)
    counts = grouped["count"].to_numpy(dtype=float)
    n = len(grouped)

    design = np.zeros((2 * n, len(models)))
    top = np.arange(n)
    bottom = n + top
    design[top, model_a] = np.log(base)
    design[top, model_b] = -np.log(base)
    design[bottom, model_a] = np.log(base)
    design[bottom, model_b] = -np.log(base)

    labels = np.concatenate([np.ones(n), np.zeros(n)])
    sample_weights = np.concatenate([(1.0 - prefs) * counts, prefs * counts])
    if sample_weights.sum() == 0:
        return {}

    model = LogisticRegression(fit_intercept=False, C=1e10, tol=1e-6, max_iter=1000)
    model.fit(design, labels, sample_weight=sample_weights)
    ratings = scale * model.coef_[0] + init_rating
    if baseline_model is not None and baseline_model in models.index:
        ratings += baseline_rating - ratings[models[baseline_model]]
    return dict(pd.Series(ratings, index=models.index))


def fit_reference_ratings(
    battles: pd.DataFrame, *, baseline_model: str | None
) -> dict[str, float]:
    """Fit the reference scale from the selected hard or soft preferences."""
    labeled = battles.dropna(subset=["reference_pref"])
    require_connected_pool(labeled)
    return fit_bradley_terry(
        labeled, pref_col="reference_pref", baseline_model=baseline_model
    )


def fit_frozen_rating(
    battles: pd.DataFrame,
    candidate: str,
    references: dict[str, float],
    *,
    pref_col: str,
    group_col: str,
    n_bootstraps: int = 200,
    seed: int = 42,
) -> dict[str, float | int]:
    """Fit only the candidate, with intervals conditional on frozen reference ratings.

    Preferences use 0 for A wins and 1 for B wins. Resampling whole prompt groups
    keeps repeated judgments and answer orders together. Perfect wins/losses have
    unbounded maximum-likelihood ratings, reported as positive/negative infinity.
    """
    if n_bootstraps < 0:
        raise ValueError("n_bootstraps must be non-negative.")
    if candidate in references:
        raise ValueError("The candidate must not already be a frozen reference model.")
    is_a, is_b = battles.model_a.eq(candidate), battles.model_b.eq(candidate)
    if not (is_a ^ is_b).all():
        raise ValueError("Every comparison must contain the candidate exactly once.")
    opponents = battles.model_b.where(is_a, battles.model_a)
    opponent_ratings = opponents.map(references).to_numpy(dtype=float)
    if not np.isfinite(opponent_ratings).all():
        raise ValueError("Every opponent must have a finite frozen reference rating.")
    preferences = pd.to_numeric(battles[pref_col], errors="raise")
    valid = preferences.notna()
    if not preferences[valid].between(0, 1).all():
        raise ValueError("Preferences must be between zero and one.")
    if not valid.any():
        raise ValueError("No valid candidate judgments remain.")
    targets = preferences.where(is_b, 1 - preferences)[valid].to_numpy(dtype=float)
    opponents = opponent_ratings[valid.to_numpy()]

    def fit(positions):
        target = targets[positions].mean()
        if target == 0 or target == 1:
            return float("-inf") if target == 0 else float("inf")
        ratings = opponents[positions]
        shift = 400 * np.log10(target / (1 - target))
        lower, upper = ratings.min() + shift, ratings.max() + shift
        if lower == upper:
            return float(lower)
        return float(
            brentq(
                lambda rating: (
                    expit((rating - ratings) * np.log(10) / 400).mean() - target
                ),
                lower - 1,
                upper + 1,
            )
        )

    low = high = float("nan")
    if n_bootstraps:
        if group_col not in battles or battles.loc[valid, group_col].isna().any():
            raise ValueError("Every valid judgment requires a bootstrap group.")
        clusters = list(
            battles.loc[valid].groupby(group_col, sort=False).indices.values()
        )
        rng = np.random.default_rng(seed)
        samples = [
            fit(positions)
            for positions in resample_clusters(clusters, n_bootstraps, rng)
        ]
        # Order-statistic quantiles preserve infinite endpoints without inf-inf arithmetic.
        low, high = np.quantile(samples, [0.025, 0.975], method="inverted_cdf")
    return {
        "rating": fit(np.arange(len(targets))),
        "ci_low": float(low),
        "ci_high": float(high),
        "num_comparisons": len(targets),
        "num_missing": int((~valid).sum()),
        "n_bootstraps": n_bootstraps,
    }


def arena_anchor_battles(
    df_arena_all: pd.DataFrame, *, min_battles: int = 500
) -> pd.DataFrame:
    """Build scoring anchors from selected reference comparisons."""
    frame = df_arena_all.loc[:, ["model_a", "model_b", "reference_pref"]].copy()
    frame["pref"] = frame["reference_pref"]
    frame = frame[has_support(frame, min_battles)]
    frame["pref_hard"] = hard_preferences(frame["pref"])
    return frame


def _largest_component(frame: pd.DataFrame) -> pd.DataFrame:
    """Keep comparisons among the largest strongly connected set of models."""
    names = sorted(set(frame.model_a) | set(frame.model_b))
    lookup = {name: i for i, name in enumerate(names)}
    a, b = frame.model_a.map(lookup), frame.model_b.map(lookup)
    y = frame.reference_pref
    src = np.r_[a[y < 1], b[y > 0]]
    dst = np.r_[b[y < 1], a[y > 0]]
    graph = coo_matrix(
        (np.ones(len(src)), (src, dst)), shape=(len(names), len(names))
    ).tocsr()
    _, labels = connected_components(graph, directed=True, connection="strong")
    largest = np.bincount(labels).argmax()
    keep = {name for name, label in zip(names, labels, strict=True) if label == largest}
    return frame.loc[frame.model_a.isin(keep) & frame.model_b.isin(keep)]


def reference_pool(frame: pd.DataFrame, minimum: int) -> pd.DataFrame:
    """Return rows of the supported, strongly connected model_a/model_b graph.

    reference_pref sets win directions. Repeatedly drop models below minimum
    comparisons and keep the largest strongly connected component.
    """
    while not frame.empty:
        before = len(frame)
        frame = frame.loc[has_support(frame, minimum)]
        if not frame.empty:
            frame = _largest_component(frame)
        if len(frame) == before:
            return frame.copy()
    raise ValueError("No supported connected reference graph remains")


def eligible_reference_battles(
    references: pd.DataFrame,
    ratings: Sequence[tuple[str, BradleyTerryMetric]],
    *,
    labels: Literal["human", "judge"],
) -> pd.DataFrame:
    """Keep original battle rows supported by every requested rating method."""
    # Before judging, only the topology is known. Check support again after labeling.
    graph = references if labels == "human" else references.assign(reference_pref=0.5)
    minimum = max(metric.reference_min_battles for _, metric in ratings)
    supported = reference_pool(graph, minimum)
    models = set(supported.model_a) | set(supported.model_b)
    missing = {
        metric.baseline_model
        for _, metric in ratings
        if metric.baseline_model is not None
    } - models
    if missing:
        raise ValueError(f"Reference pool lacks rating anchors: {sorted(missing)}")
    return references.loc[supported.index]


def reference_intervals(
    scoring: pd.DataFrame,
    *,
    baseline: str | None,
    bootstraps: int,
    seed: int,
    group_col: str,
) -> pd.DataFrame:
    """Return one row per valid bootstrap fit and one rating column per model.

    Resample whole groups from group_col using model_a, model_b and reference_pref.
    At least 90% of draws must retain a connected graph spanning every model.
    """
    models = set(scoring.model_a) | set(scoring.model_b)
    clusters = list(scoring.groupby(group_col, sort=True).indices.values())
    scoring = scoring.loc[:, ["model_a", "model_b", "reference_pref"]]
    rng = np.random.default_rng(seed)
    samples = []
    for positions in resample_clusters(clusters, bootstraps, rng):
        sample = scoring.iloc[positions]
        try:
            connected = reference_pool(sample, 1)
        except ValueError:
            continue
        if (
            len(connected) != len(sample)
            or (set(sample.model_a) | set(sample.model_b)) != models
        ):
            continue
        samples.append(
            fit_bradley_terry(
                sample, pref_col="reference_pref", baseline_model=baseline
            )
        )
    if len(samples) < bootstraps * 0.9:
        raise ValueError(
            "Too many disconnected reference bootstrap replicates; increase graph support"
        )
    return pd.DataFrame(samples)
