"""Construction and execution of metrics for annotations and battles."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from inspect import Parameter, signature
from typing import TYPE_CHECKING, Protocol

import numpy as np
import pandas as pd

from judgearena.battles import hard_preferences, judged_battles, pairwise_aliases
from judgearena.benchmarks.elo.scoring import BradleyTerryMetric
from judgearena.benchmarks.meta_eval.scoring import (
    MetaEvalAgreementMetric,
    MetaEvalEloGapMetric,
    MetaEvalRankingMetric,
)
from judgearena.benchmarks.pairwise.scoring.metrics import (
    AbsoluteScoreMetric,
    LengthControlledWinrateMetric,
    PairwiseWinRateMetric,
)
from judgearena.log import get_logger
from judgearena.utils.extensions import (
    load_python_object,
    load_task_components,
    loading_component,
    python_reference,
)

if TYPE_CHECKING:
    from judgearena.artifacts.prepared import ObservedMetrics
    from judgearena.config import RunConfig

logger = get_logger(__name__)


class _Metric(Protocol):
    """The calculation and renderer supplied by every metric implementation."""

    def calculate(
        self, battles: pd.DataFrame, **runtime: object
    ) -> dict[str, object]: ...

    @staticmethod
    def render(result: dict[str, object]) -> str: ...


class MetricRequest(Protocol):
    """The request fields needed to construct and group one metric."""

    metric: str
    name: str | None
    breakdown_by: tuple[str, ...]

    @property
    def parameters(self) -> Mapping[str, object]:
        """Keyword arguments supplied to the metric constructor."""
        ...


@dataclass(frozen=True)
class MeanScoreMetric:
    """Average scalar scores and any parsed.details.criteria scores, counting missing values."""

    def calculate(self, annotations: pd.DataFrame) -> dict[str, object]:
        result = self._summarize(annotations["score"])
        if "parsed" in annotations:
            values = [
                parsed["details"].get("criteria", {})
                if isinstance(parsed, dict) and isinstance(parsed.get("details"), dict)
                else {}
                for parsed in annotations.parsed
            ]
            criteria = pd.DataFrame(
                [value if isinstance(value, dict) else {} for value in values],
                index=annotations.index,
            ).apply(pd.to_numeric, errors="coerce")
            criteria = criteria.replace([np.inf, -np.inf], np.nan).dropna(
                axis=1, how="all"
            )
            if len(criteria.columns):
                result["criteria"] = {
                    name: self._summarize(criteria[name]) for name in criteria
                }
        return result

    @staticmethod
    def _summarize(scores: pd.Series) -> dict[str, object]:
        scores = pd.to_numeric(scores, errors="raise")
        if not np.isfinite(scores.dropna()).all():
            raise ValueError("Scores must be finite or missing.")
        return {
            "score": float(scores.mean()) if scores.notna().any() else None,
            "num_samples": len(scores),
            "num_missing": int(scores.isna().sum()),
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        return f"Mean score: {result['score']} ({result['num_missing']} missing)"


_METRIC_TYPES: dict[str, type[_Metric]] = {
    "mean_score": MeanScoreMetric,
    "pairwise_win_rate": PairwiseWinRateMetric,
    "length_controlled_winrate": LengthControlledWinrateMetric,
    "bradley_terry": BradleyTerryMetric,
    "meta_eval_agreement": MetaEvalAgreementMetric,
    "meta_eval_elo_gap": MetaEvalEloGapMetric,
    "meta_eval_ranking": MetaEvalRankingMetric,
    "absolute_score": AbsoluteScoreMetric,
}

ConfiguredMetric = tuple[MetricRequest, _Metric | Exception]
ConfiguredMetrics = tuple[ConfiguredMetric, ...]
MetricRuntime = Mapping[str, Mapping[str, object]]


def register_metric[T: type[_Metric]](name: str):
    """Register a metric class for task/config use in this Python process.

    ``calculate(rows)`` consumes canonical annotations/outcomes. Optional
    ``required_columns`` lists its input fields; failures are saved as ``error``.
    Pairwise rows have model_a/model_b/pref; independent rows have model/parsed.
    Scalar score and candidate score_A/score_B depend on the selected parser.
    Declare seed for metric-owned randomness and references for: pairwise baselines,
    Elo anchor models, or the selected meta-evaluation model pool, respectively.
    """

    def register(metric: T) -> T:
        if loading_component():
            return metric
        if not name or name in _METRIC_TYPES:
            raise ValueError(f"Metric {name!r} is empty or already registered.")
        _METRIC_TYPES[name] = metric
        return metric

    return register


def available_metrics() -> tuple[str, ...]:
    """Return the stable set of supported metric identifiers."""
    load_task_components()
    return tuple(sorted(_METRIC_TYPES))


def _metric_type(name: str) -> type[_Metric]:
    reference = python_reference(name)
    if reference is not None:
        metric = load_python_object(*reference)
        if not isinstance(metric, type) or not all(
            callable(getattr(metric, method, None))
            for method in ("calculate", "render")
        ):
            raise ValueError(
                f"{name!r} must reference a metric class with calculate and render."
            )
        return metric
    load_task_components()
    try:
        return _METRIC_TYPES[name]
    except KeyError as exc:
        choices = ", ".join(available_metrics())
        raise ValueError(
            f"Unknown metric {name!r}; available metrics: {choices}."
        ) from exc


def build_metric(name: str, parameters: Mapping[str, object] | None = None) -> _Metric:
    """Build one fresh, configured metric instance."""
    try:
        return _metric_type(name)(**dict(parameters or {}))
    except (TypeError, ValueError) as exc:
        raise ValueError(f"Invalid parameters for metric {name!r}: {exc}") from exc


def build_metrics(
    requests: Sequence[MetricRequest],
    *,
    parameter_overrides_by_metric: Mapping[str, Mapping[str, object]] | None = None,
    strict: bool = False,
) -> ConfiguredMetrics:
    """Return request/metric pairs in request order, applying named parameter overrides.

    With strict=True, raise the first construction error. By default each
    failed request is paired with its exception so the report can include it.
    """
    overrides = parameter_overrides_by_metric or {}
    configured: list[tuple[MetricRequest, _Metric | Exception]] = []
    for request in requests:
        parameters = dict(request.parameters)
        parameters.update(
            overrides.get(getattr(request, "name", None) or request.metric, {})
        )
        try:
            metric = build_metric(request.metric, parameters)
            configured.append((request, metric))
        except Exception as exc:
            if strict:
                raise
            logger.warning("Skipping metric %r: %s", request.metric, exc)
            configured.append((request, exc))
    return tuple(configured)


def prefetch_metrics(requests: Sequence[MetricRequest]) -> None:
    """Prepare external scoring assets, failing if a metric cannot be prepared."""
    for _, metric in build_metrics(requests, strict=True):
        prefetch = getattr(metric, "prefetch", None)
        if prefetch is not None:
            prefetch()


def _group_value(value: object) -> object:
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def calculate_metrics(
    battles: pd.DataFrame,
    metrics: Sequence[ConfiguredMetric],
    *,
    runtime: Mapping[str, object] | None = None,
    runtime_by_metric: MetricRuntime | None = None,
) -> dict[str, dict[str, object]]:
    """Supply accepted runtime keywords and record failures without losing annotations.

    Only explicitly named runtime parameters are forwarded. Metrics own their
    randomness; seed and references pass through unchanged. Per-metric inputs
    override shared runtime values using the metric request name.
    """
    runtime = runtime or {}
    calculated: dict[str, dict[str, object]] = {}
    for request, metric in metrics:
        name = getattr(request, "name", None) or request.metric
        try:
            if isinstance(metric, Exception):
                raise metric
            parameters = signature(metric.calculate).parameters
            kwargs = {
                key: value
                for key, value in {
                    **runtime,
                    **(runtime_by_metric or {}).get(name, {}),
                }.items()
                if key in parameters
                and parameters[key].kind
                in (Parameter.POSITIONAL_OR_KEYWORD, Parameter.KEYWORD_ONLY)
            }
            missing = set(getattr(metric, "required_columns", ())) - set(
                battles.columns
            )
            if missing:
                raise ValueError(f"Missing metric columns: {sorted(missing)}")
        except Exception as exc:
            logger.warning("Skipping metric %r: %s", request.metric, exc)
            calculated[name] = {"error": str(exc)}
            continue
        try:
            values = dict(metric.calculate(battles, **kwargs))
        except Exception as exc:
            logger.warning("Overall metric %r failed: %s", name, exc)
            values = {"error": str(exc)}
        if request.breakdown_by:
            groups: dict[str, list[dict[str, object]]] = {}
            for field in request.breakdown_by:
                try:
                    entries = []
                    for key, group in battles.groupby(field, sort=False, dropna=False):
                        group_kwargs = kwargs
                        references = kwargs.get("reference_battles")
                        if references is not None and field in references:
                            values_by_group = references[field]
                            mask = (
                                values_by_group.isna()
                                if pd.isna(key)
                                else values_by_group.eq(key)
                            )
                            group_kwargs = {
                                **kwargs,
                                "reference_battles": references.loc[mask],
                            }
                        try:
                            result = metric.calculate(group, **group_kwargs)
                        except Exception as exc:
                            label = f"{field}={key!r}"
                            values.setdefault("breakdown_errors", {})[label] = str(exc)
                            logger.warning("Skipping %r group %s: %s", name, label, exc)
                            continue
                        entries.append({"group": _group_value(key), "values": result})
                    groups[field] = entries
                except Exception as exc:
                    values.setdefault("breakdown_errors", {})[field] = str(exc)
                    logger.warning(
                        "Skipping metric %r breakdown %r: %s",
                        request.metric,
                        field,
                        exc,
                    )
            values["groups"] = groups
        calculated[name] = values
    return calculated


def _indent(text: str, prefix: str = "  ") -> str:
    return "\n".join(f"{prefix}{line}" for line in text.splitlines())


def render_metrics(
    results: Mapping[str, dict[str, object]], metrics: ConfiguredMetrics = ()
) -> str:
    """Render with this run's metrics, falling back to registered names."""
    configured = {
        getattr(request, "name", None) or request.metric: metric
        for request, metric in metrics
    }
    sections: list[str] = []
    for name, result in results.items():
        if "error" in result:
            sections.append(f"{name}: failed — {result['error']}")
            if "groups" not in result:
                continue
        try:
            metric_type = configured.get(name)
            if metric_type is None:
                metric_type = _metric_type(name)
            if isinstance(metric_type, Exception):
                raise metric_type
            overall = {
                key: value
                for key, value in result.items()
                if key not in ("groups", "breakdown_errors", "error")
            }
            if overall:
                sections.append(metric_type.render(overall))
            elif "error" not in result and not any(
                group["values"]
                for groups in result.get("groups", {}).values()
                for group in groups
            ):
                sections.append(f"{name}: unavailable")
            for field, error in result.get("breakdown_errors", {}).items():
                sections.append(f"{field}: failed — {error}")
            for field, groups in result.get("groups", {}).items():
                for group in groups:
                    rendered = (
                        metric_type.render(group["values"])
                        if group["values"]
                        else f"{name}: unavailable"
                    )
                    sections.append(f"{field}={group['group']}:\n{_indent(rendered)}")
        except Exception as exc:
            logger.warning("Skipping rendering for metric %r: %s", name, exc)
    return "\n\n".join(sections)


def score_reference_model(
    cfg: RunConfig,
    metrics: ObservedMetrics,
    outcomes: pd.DataFrame,
    model: str,
    *,
    human: bool = False,
) -> dict[str, dict[str, object]]:
    """Return metric results keyed by request name for a historical model.

    Supply comparisons containing both model names and their preferences. Set
    human=True for human-labeled rows. Judge-labeled rows use cfg's judge settings.
    """
    if not metrics:
        return {}
    frame = outcomes.loc[
        (outcomes.model_a == model) | (outcomes.model_b == model)
    ].copy()
    if human:
        frame = frame.assign(
            evaluation_model=model,
            pref_hard=hard_preferences(frame.pref),
            **pairwise_aliases(frame, model_is_a=frame.model_a == model),
        )
    else:
        assert cfg.judge.model is not None
        frame = judged_battles(
            frame,
            evaluation_model=model,
            judge=cfg.judge.model,
            judge_temperature=cfg.judge.temperature,
            judge_max_out_tokens=cfg.judge.max_out_tokens,
        )
    return calculate_metrics(
        frame,
        metrics,
        runtime={
            "seed": cfg.run.seed,
            "references": sorted(frame.baseline.unique().tolist()),
        },
    )
