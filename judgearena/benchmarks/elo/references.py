"""Fit, save and reuse reference scales for prepared battle panels."""

import pandas as pd

from judgearena.battles import hard_preferences, has_support
from judgearena.benchmarks.elo.rating import (
    fit_reference_ratings,
    reference_intervals,
    reference_pool,
)


def configured_metrics(cfg):
    """Separate metrics that need a reference scale from those evaluated on observed rows."""
    from judgearena.benchmarks.elo.scoring import BradleyTerryMetric
    from judgearena.benchmarks.scoring import build_metrics

    configured = build_metrics(
        cfg.resolved_task.spec.protocol.scoring.metrics, strict=True
    )
    if not configured:
        raise ValueError("A leaderboard requires at least one metric")
    ratings = []
    observed = []
    for request, metric in configured:
        if isinstance(metric, BradleyTerryMetric) and metric.fit_mode == "frozen":
            ratings.append((request.name or request.metric, metric))
        else:
            observed.append((request, metric))
    return ratings, observed


def battle_groups(frame, field):
    if field is None:
        yield None, frame
        return
    if field not in frame or frame[field].isna().any():
        raise ValueError(f"Rating breakdown requires a nonmissing {field!r} column")
    yield from frame.groupby(field, sort=True, observed=True)


def reference_rating_table(outcomes, configured, *, seed, group_by=None):
    """Rate every reference model for each group and method, with grouped intervals."""
    records = []
    for group, frame in battle_groups(outcomes, group_by):
        expected_models = set(frame.model_a) | set(frame.model_b)
        frame = frame.dropna(subset=["pref"])
        names = set(frame.model_a) | set(frame.model_b)
        if frame.empty or names != expected_models:
            raise ValueError(
                f"{group}: insufficient valid judgments for reference models"
            )
        for method, metric in configured:
            baseline = metric.baseline_model
            bootstraps = metric.n_bootstraps
            scoring = frame.assign(
                reference_pref=frame.pref
                if metric.soft
                else hard_preferences(frame.pref)
            )
            if (
                metric.reference_min_battles
                and not has_support(scoring, metric.reference_min_battles).all()
            ):
                raise ValueError(
                    f"{group}/{method}: reference models must each have at least "
                    f"{metric.reference_min_battles} comparisons"
                )
            connected = reference_pool(scoring, 1)
            if len(connected) != len(scoring) or (
                baseline is not None and baseline not in names
            ):
                raise ValueError(
                    f"{group}/{method}: reference graph must be connected with baseline present"
                )
            values = fit_reference_ratings(scoring, baseline_model=baseline)
            distribution = (
                reference_intervals(
                    scoring,
                    baseline=baseline,
                    bootstraps=bootstraps,
                    seed=seed,
                    group_col=metric.bootstrap_group,
                )
                if bootstraps
                else None
            )
            records.extend(
                dict(
                    **({group_by: group} if group_by else {}),
                    method=method,
                    model=model,
                    rating=value,
                    **(
                        {
                            "ci_low": float(distribution[model].quantile(0.025)),
                            "ci_high": float(distribution[model].quantile(0.975)),
                            "valid_bootstraps": len(distribution),
                        }
                        if distribution is not None
                        else {}
                    ),
                )
                for model, value in values.items()
            )
    return pd.DataFrame(
        records,
        columns=[
            *([group_by] if group_by else []),
            "method",
            "model",
            "rating",
            "ci_low",
            "ci_high",
            "valid_bootstraps",
        ],
    )


def reference_scopes(cfg, battles, panel, configured):
    """Validate requested rating breakdowns before judging any reference battles."""
    requests = {
        request.name or request.metric: request
        for request in cfg.resolved_task.spec.protocol.scoring.metrics
    }
    rating_scopes = {None: configured}
    for name, metric in configured:
        if metric.n_bootstraps and any(
            metric.bootstrap_group not in frame
            or frame[metric.bootstrap_group].isna().any()
            for frame in (battles, panel)
        ):
            raise ValueError(
                f"Bootstrap group {metric.bootstrap_group!r} must be present on every reference and panel row"
            )
        for field in requests[name].breakdown_by:
            if field in {
                "model",
                "method",
                "rating",
                "ci_low",
                "ci_high",
                "valid_bootstraps",
                "entry_type",
            }:
                raise ValueError(
                    f"Rating breakdown {field!r} conflicts with a rating column"
                )
            if any(
                field not in frame or frame[field].isna().any()
                for frame in (battles, panel)
            ):
                raise ValueError(
                    f"Rating breakdown {field!r} must be present on every reference and panel row"
                )
            rating_scopes.setdefault(field, []).append((name, metric))
    for field, metrics in rating_scopes.items():
        if not metrics:
            continue
        reference_groups = dict(battle_groups(battles, field))
        panel_groups = dict(battle_groups(panel, field))
        if missing := panel_groups.keys() - reference_groups.keys():
            raise ValueError(
                f"No reference battles for panel groups {field}={list(missing)}"
            )
        for group, references in reference_groups.items():
            # Before judging, counts and topology are known; win directions may change.
            scope = "overall" if field is None else f"{field}={group}"
            try:
                support = reference_pool(
                    references[["model_a", "model_b"]].assign(reference_pref=0.5),
                    max(metric.reference_min_battles for _, metric in metrics),
                )
            except ValueError as exc:
                raise ValueError(
                    f"{scope}: insufficient connected reference battles"
                ) from exc
            supported = set(support.model_a) | set(support.model_b)
            expected = set(references.model_a) | set(references.model_b)
            expected.update(
                metric.baseline_model
                for _, metric in metrics
                if metric.baseline_model is not None
            )
            if group in panel_groups:
                expected.update(panel_groups[group].opponent_model)
            if missing := expected - supported:
                raise ValueError(
                    f"Insufficient reference support ({scope}) for {sorted(missing)}. "
                    "Select a supported population with run.filters on model_a and model_b."
                )
    methods = [
        {
            "name": name,
            "soft": metric.soft,
            "breakdown_by": list(requests[name].breakdown_by),
            "baseline_model": metric.baseline_model,
            "n_bootstraps": metric.n_bootstraps,
            "bootstrap_group": metric.bootstrap_group,
        }
        for name, metric in configured
    ]
    return rating_scopes, methods


def fit_panel_ratings(outcomes, rating_scopes, *, seed):
    rating_tables = []
    for field, methods in rating_scopes.items():
        if methods:
            rating_tables.append(
                reference_rating_table(outcomes, methods, seed=seed, group_by=field)
            )
    return (
        pd.concat(rating_tables, ignore_index=True) if rating_tables else pd.DataFrame()
    )


def read_reference_ratings(path, manifest):
    """Load frozen scales, retaining group identities in older CSV releases."""
    if "ratings.parquet" in manifest["files"]:
        return pd.read_parquet(path / "ratings.parquet")
    group_by = manifest.get("group_by")
    converters = {}
    if group_by:
        # CSV inference would turn a category such as "01" into the number 1.
        values = {str(value): value for value in manifest["groups"]}
        converters[group_by] = values.__getitem__
    return (
        pd.read_csv(path / "ratings.csv", converters=converters)
        if "ratings.csv" in manifest["files"]
        else pd.DataFrame(columns=["method", "model", "rating"])
    )
