"""Selection helpers shared by release curation and judging."""

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from judgearena.battles import has_support


def comparison_groups(frame):
    """Keep sessions and identical prompt texts together, including transitive links."""
    parents = list(range(len(frame)))

    def root(i):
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


def _largest_component(frame):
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
    return frame[frame.model_a.isin(keep) & frame.model_b.isin(keep)]


def reference_pool(frame, minimum):
    """Prune low-support and disconnected models until the graph is stable."""
    while not frame.empty:
        before = len(frame)
        frame = frame[has_support(frame, minimum)]
        if not frame.empty:
            frame = _largest_component(frame)
        if len(frame) == before:
            return frame.copy()
    raise ValueError("No supported connected reference graph remains")


def battle_groups(frame, field):
    if field is None:
        yield None, frame
        return
    if field not in frame or frame[field].isna().any():
        raise ValueError(f"Rating breakdown requires a nonmissing {field!r} column")
    yield from frame.groupby(field, sort=True, observed=True)


def sample_battles(cfg, battles, settings, ratings):
    """Freeze a submission panel and the historical comparisons used to rate it."""
    from judgearena.benchmarks.pairwise.graph import select_recorded_opponents

    valid = battles.model_a.ne(battles.model_b)
    for column in ("instruction", "model_a", "model_b", "completion_a", "completion_b"):
        valid &= battles[column].map(lambda x: isinstance(x, str) and bool(x.strip()))
    if settings.labels == "human":
        if "reference_pref" not in battles:
            raise ValueError("Human releases require reference_pref")
        valid &= battles.reference_pref.between(0, 1)
    battles = battles.loc[valid].reset_index(drop=True)
    if "split_group" not in battles:
        battles["split_group"] = comparison_groups(battles)
    references = battles
    cap = settings.max_reference_comparisons
    if cap is not None and len(references) > cap:
        references = references.sample(n=cap, random_state=cfg.run.seed).sort_index()
    if ratings:
        # Judge labels are unavailable until after selection; check topology only.
        graph = (
            references
            if settings.labels == "human"
            else references.assign(reference_pref=0.5)
        )
        minimum = max(metric.reference_min_battles for _, metric in ratings)
        supported = reference_pool(graph, minimum)
        references = references.loc[supported.index]
        models = set(references.model_a) | set(references.model_b)
        missing = {metric.baseline_model for _, metric in ratings} - models
        if missing:
            raise ValueError(f"Reference pool lacks rating anchors: {sorted(missing)}")
        battles = battles[battles.model_a.isin(models) & battles.model_b.isin(models)]
    rows, opponent_is_a = select_recorded_opponents(
        cfg, battles, rng=np.random.default_rng(cfg.run.seed)
    )
    panel = rows.assign(
        opponent_slot=np.where(opponent_is_a, "a", "b"),
        opponent_model=rows.model_a.where(opponent_is_a, rows.model_b),
    )
    return references, panel


def reference_intervals(scoring, *, baseline, bootstraps, seed, group_col):
    """Resample whole prompt groups, rejecting unidentified bootstrap fits."""
    from judgearena.benchmarks.elo.rating import fit_bradley_terry, resample_clusters

    models = set(scoring.model_a) | set(scoring.model_b)
    clusters = list(scoring.groupby(group_col, sort=True).indices.values())
    scoring = scoring[["model_a", "model_b", "reference_pref"]]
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
