"""Battle-table scoring functions for Elo tasks."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import TYPE_CHECKING, Literal, NotRequired, TypedDict

import numpy as np
import pandas as pd

from judgearena.battles import (
    hard_preferences,
    has_support,
    preference_values,
    summarize_bootstrap,
)
from judgearena.benchmarks.elo.rating import (
    fit_bradley_terry,
    fit_frozen_rating,
    fit_reference_ratings,
    reference_intervals,
)

if TYPE_CHECKING:
    from judgearena.benchmarks.scoring import ConfiguredMetrics
    from judgearena.tasks.schema import MetricSpec


class RatingMethod(TypedDict):
    """Manifest settings for a fitted scale. Older releases omit grouping fields."""

    name: str
    soft: bool
    reference_pref_col: NotRequired[Literal["pref", "reference_pref"]]
    baseline_model: str | None
    n_bootstraps: int
    bootstrap_group: NotRequired[str]
    breakdown_by: NotRequired[list[str]]


@dataclass(frozen=True, kw_only=True)
class BradleyTerryMetric:
    """Configured arena-anchored Bradley-Terry calculation."""

    n_bootstraps: int = 0
    baseline_model: str | None = None
    soft: bool = True
    reference_pref_col: Literal["pref", "reference_pref"] = "reference_pref"
    fit_mode: Literal["joint", "frozen"] = "joint"
    reference_min_battles: int = 0
    bootstrap_group: str = "question_id"
    pooled_reference_breakdowns: Sequence[str] = ()

    def __post_init__(self) -> None:
        if (
            type(self.reference_min_battles) is not int
            or self.reference_min_battles < 0
        ):
            raise ValueError("reference_min_battles must be a non-negative integer")
        if not isinstance(self.pooled_reference_breakdowns, (tuple, list)) or not all(
            isinstance(field, str) and field
            for field in self.pooled_reference_breakdowns
        ):
            raise ValueError(
                "pooled_reference_breakdowns must be a list of column names"
            )
        if self.fit_mode not in {"joint", "frozen"}:
            raise ValueError("fit_mode must be frozen or joint")
        if type(self.n_bootstraps) is not int or self.n_bootstraps < 0:
            raise ValueError("n_bootstraps must be a non-negative integer")
        if self.baseline_model is not None and not isinstance(self.baseline_model, str):
            raise TypeError("baseline_model must be a string or None")
        if type(self.soft) is not bool:
            raise TypeError("soft must be a boolean")
        if self.reference_pref_col not in ("reference_pref", "pref"):
            raise ValueError("reference_pref_col must be 'reference_pref' or 'pref'")

    def reference_preferences(self, references: pd.DataFrame) -> pd.Series:
        """Read the configured historical outcome, preserving any missing values."""
        if self.reference_pref_col not in references:
            raise ValueError(
                f"Reference battles are missing the selected preference column "
                f"{self.reference_pref_col!r}."
            )
        values = references[self.reference_pref_col]
        return preference_values(values) if self.soft else hard_preferences(values)

    def group_references(self, references: pd.DataFrame, field: str) -> bool:
        """Use group-specific references unless this breakdown requests a pooled scale."""
        if field in self.pooled_reference_breakdowns:
            return False
        if self.fit_mode == "frozen" and field not in references:
            raise ValueError(f"Reference battles lack breakdown column {field!r}.")
        return field in references

    def validate_references(
        self,
        battles: pd.DataFrame,
        *,
        annotate_references: bool,
        runtime: Mapping[str, object],
    ) -> None:
        """Check the selected column unless the judge will supply it."""
        if runtime.get("reference_ratings") is not None:
            return
        prepared = runtime.get("reference_battles")
        if isinstance(prepared, pd.DataFrame):
            battles = prepared
        elif annotate_references and self.reference_pref_col == "pref":
            return
        if not self.reference_preferences(battles).notna().any():
            raise ValueError(
                f"No valid reference judgments in {self.reference_pref_col!r}."
            )

    def calculate(
        self,
        battles: pd.DataFrame,
        *,
        seed: int = 0,
        reference_ratings: pd.DataFrame | None = None,
        rating_scopes: tuple[str | None, ...] = (None,),
        reference_battles: pd.DataFrame | None = None,
    ) -> dict[str, object]:
        """Fit the candidate from judged battles and any supplied reference labels."""
        missing = sorted({"model_a", "model_b"} - set(battles))
        if missing:
            raise ValueError(f"Bradley-Terry battles are missing columns: {missing}.")

        # Without role metadata, a plain pref-only table is generic point
        # scoring. Recorded reference labels identify a historical table.
        scoring_battles = battles.reset_index(drop=True)
        if "evaluation_model" in battles:
            historical = scoring_battles.evaluation_model.isna()
        else:
            historical = pd.Series(
                reference_battles is None
                and ("reference_pref" in battles or self.reference_pref_col == "pref"),
                index=scoring_battles.index,
            )
        scoring_battles["rating_pref"] = np.nan
        if historical.any():
            scoring_battles.loc[historical, "rating_pref"] = self.reference_preferences(
                scoring_battles.loc[historical]
            )
        if not historical.all():
            candidate_col = "pref" if self.soft else "pref_hard"
            if candidate_col not in battles:
                raise ValueError(
                    f"Bradley-Terry battles are missing columns: {[candidate_col]}."
                )
            scoring_battles.loc[~historical, "rating_pref"] = preference_values(
                scoring_battles.loc[~historical, candidate_col]
            )
        if reference_battles is not None:
            references = reference_battles.assign(
                rating_pref=self.reference_preferences(reference_battles),
                evaluation_model=None,
            )
            scoring_battles = pd.concat(
                [scoring_battles, references], ignore_index=True
            )
            historical = pd.concat(
                [historical, pd.Series(True, index=references.index)], ignore_index=True
            )
        if historical.any():
            reference_rows = scoring_battles.loc[historical]
            valid = reference_rows.dropna(subset=["rating_pref"])
            missing_models = (
                set(reference_rows.model_a) | set(reference_rows.model_b)
            ) - (set(valid.model_a) | set(valid.model_b))
            if valid.empty or missing_models:
                raise ValueError(
                    f"No valid reference judgments in {self.reference_pref_col!r} "
                    f"for models {sorted(missing_models)}."
                )
            if self.reference_min_battles:
                valid = valid.loc[has_support(valid, self.reference_min_battles)]
            scoring_battles = scoring_battles.loc[
                ~historical | scoring_battles.index.isin(valid.index)
            ]
        if len(historical) and historical.all():
            ratings = fit_reference_ratings(
                scoring_battles,
                pref_col="rating_pref",
                baseline_model=self.baseline_model,
            )
            result = {"ratings": ratings}
            if self.n_bootstraps:
                if (
                    self.bootstrap_group not in scoring_battles
                    or scoring_battles[self.bootstrap_group].isna().any()
                ):
                    raise ValueError(
                        f"Reference bootstraps require a nonmissing {self.bootstrap_group!r} column."
                    )
                draws = reference_intervals(
                    scoring_battles,
                    baseline=self.baseline_model,
                    bootstraps=self.n_bootstraps,
                    seed=seed,
                    group_col=self.bootstrap_group,
                    pref_col="rating_pref",
                )
                result["bootstrap_ratings"] = draws.to_dict("records")
            return result
        if self.fit_mode == "frozen":
            return self._calculate_frozen(
                scoring_battles,
                seed=seed,
                reference_ratings=reference_ratings,
                rating_scopes=rating_scopes,
            )
        point_ratings = fit_bradley_terry(
            scoring_battles, pref_col="rating_pref", baseline_model=self.baseline_model
        )
        if "evaluation_model" not in scoring_battles:
            if self.n_bootstraps > 0:
                raise ValueError(
                    "Bootstrapped Bradley-Terry battles require an evaluation_model column."
                )
            return {"ratings": point_ratings}

        evaluation_models = scoring_battles["evaluation_model"].dropna().unique()
        if len(evaluation_models) != 1:
            raise ValueError(
                "Bradley-Terry requires exactly one model under evaluation."
            )
        evaluation_model = str(evaluation_models[0])
        rng = np.random.default_rng(seed)

        reference_battles = scoring_battles.loc[
            scoring_battles.evaluation_model.isna()
        ].dropna(subset=["rating_pref"])
        # A joint fit can anchor on the candidate. A historical-only comparison cannot.
        fitted_references = {}
        if not reference_battles.empty and (
            self.baseline_model is None
            or self.baseline_model
            in (set(reference_battles.model_a) | set(reference_battles.model_b))
        ):
            fitted_references = fit_reference_ratings(
                reference_battles,
                pref_col="rating_pref",
                baseline_model=self.baseline_model,
            )

        battle_counts: dict[str, int] = {}
        for model in pd.concat(
            [scoring_battles["model_a"], scoring_battles["model_b"]]
        ):
            battle_counts[model] = battle_counts.get(model, 0) + 1

        bootstrap_ratings: list[dict[str, float]] = []
        for _ in range(self.n_bootstraps):
            sample = scoring_battles.sample(
                n=len(scoring_battles),
                replace=True,
                random_state=int(rng.integers(0, 2**31)),
            )
            bootstrap_ratings.append(
                fit_bradley_terry(
                    sample, pref_col="rating_pref", baseline_model=self.baseline_model
                )
            )

        rating_entries = (
            summarize_bootstrap(bootstrap_ratings, battle_counts, evaluation_model)
            if bootstrap_ratings
            else []
        )
        mean_ratings = {entry.model: entry.rating for entry in rating_entries}
        overlap = [
            model
            for model in mean_ratings
            if model in fitted_references and model != evaluation_model
        ]
        mae_vs_reference = (
            float(
                np.mean(
                    [
                        abs(mean_ratings[model] - fitted_references[model])
                        for model in overlap
                    ]
                )
            )
            if overlap
            else float("nan")
        )
        model_rating_values = [
            ratings[evaluation_model]
            for ratings in bootstrap_ratings
            if evaluation_model in ratings
        ]

        return {
            "ratings": point_ratings,
            "rating": float(np.mean(model_rating_values))
            if model_rating_values
            else float("nan"),
            "rating_std": float(np.std(model_rating_values))
            if model_rating_values
            else float("nan"),
            "rating_n_bootstraps": len(model_rating_values),
            "mean_ratings": mean_ratings,
            "reference_ratings": fitted_references,
            "bootstrap_ratings": bootstrap_ratings,
            "rating_entries": [asdict(entry) for entry in rating_entries],
            "battle_counts": battle_counts,
            "mae_vs_reference": mae_vs_reference,
            "mae_num_models": len(overlap),
            "n_bootstraps": self.n_bootstraps,
            "method": "Soft-ELO" if self.soft else "ELO",
            "evaluation_model": evaluation_model,
            "llm_judged_battles": int(
                scoring_battles["evaluation_model"].notna().sum()
            ),
            "reference_anchor_battles": len(reference_battles),
        }

    def _calculate_frozen(
        self,
        battles: pd.DataFrame,
        *,
        seed: int,
        reference_ratings: pd.DataFrame | None = None,
        rating_scopes: tuple[str | None, ...] = (None,),
    ) -> dict[str, object]:
        """Fit one candidate against model/rating rows for each requested scope.

        None selects the overall scale. Each named column selects an independent
        breakdown, fitting the candidate against the matching group's references.
        """
        candidates = battles["evaluation_model"].dropna().unique()
        if len(candidates) != 1:
            raise ValueError("Frozen Elo requires exactly one model under evaluation.")
        candidate = str(candidates[0])
        judgments = battles.loc[battles.evaluation_model.notna()]

        def fit(
            frame: pd.DataFrame, references: dict[str, float]
        ) -> dict[str, float | int]:
            """Fit the candidate against one scope's fixed opponent ratings."""
            return fit_frozen_rating(
                frame,
                candidate,
                references,
                pref_col="rating_pref",
                group_col=self.bootstrap_group,
                n_bootstraps=self.n_bootstraps,
                seed=seed,
            )

        if reference_ratings is not None:
            fields = [field for field in rating_scopes if field is not None]
            result: dict[str, object] = {}
            if None in rating_scopes:
                pooled = reference_ratings.loc[
                    reference_ratings[fields].isna().all(axis=1)
                ]
                result.update(
                    fit(judgments, pooled.set_index("model").rating.to_dict())
                )
            if fields:
                groups = {}
                for field in fields:
                    groups[field] = [
                        {
                            "group": group,
                            "values": fit(
                                frame,
                                reference_ratings.loc[
                                    reference_ratings[field].eq(group)
                                ]
                                .set_index("model")
                                .rating.to_dict(),
                            ),
                        }
                        for group, frame in judgments.groupby(field, sort=True)
                    ]
                result["groups"] = groups
            return result
        reference_battles = battles.loc[battles.evaluation_model.isna()]
        references = fit_reference_ratings(
            reference_battles,
            pref_col="rating_pref",
            baseline_model=self.baseline_model,
        )
        values = fit(judgments, references)
        ratings = {**references, candidate: values["rating"]}
        counts = pd.concat([battles.model_a, battles.model_b]).value_counts()
        return {
            **values,
            "ratings": ratings,
            "rating_entries": [
                {
                    "model": model,
                    "rating": rating,
                    "ci_low": values["ci_low"] if model == candidate else rating,
                    "ci_high": values["ci_high"] if model == candidate else rating,
                    "n_battles": int(counts[model]),
                    "source": "evaluated" if model == candidate else "reference",
                }
                for model, rating in ratings.items()
            ],
            "reference_ratings": references,
            "evaluation_model": candidate,
            "fit_mode": "frozen",
        }

    @staticmethod
    def render(values: dict[str, object]) -> str:
        """Render point or arena-anchored Bradley-Terry values."""
        if "rating" in values and "ratings" not in values:
            return (
                f"Rating: {values['rating']:.1f} "
                f"[{values['ci_low']:.1f}, {values['ci_high']:.1f}]"
            )
        if "method" not in values:
            lines = ["bradley_terry ratings:"]
            ratings = values["ratings"]
            if not ratings:
                lines.append("  Not enough data to compute ratings.")
            else:
                lines.extend(
                    f"  {model}: {rating:.1f}"
                    for model, rating in sorted(
                        ratings.items(), key=lambda item: -item[1]
                    )
                )
            if values.get("fit_mode") == "frozen":
                lines.append(
                    f"{values['evaluation_model']}: {values['rating']:.1f} "
                    f"[{values['ci_low']:.1f}, {values['ci_high']:.1f}]"
                )
            return "\n".join(lines)
        lines = [
            f"bradley_terry: {values['method']} ratings "
            f"({values['n_bootstraps']} bootstraps)",
            f"{values['llm_judged_battles']} judged battles and "
            f"{values['reference_anchor_battles']} reference anchor battles",
        ]
        entries = values["rating_entries"]
        if not entries:
            ratings = values["ratings"]
            if ratings:
                lines.append("Point ratings:")
                lines.extend(
                    f"  {model}: {rating:.1f}"
                    for model, rating in sorted(
                        ratings.items(), key=lambda item: -item[1]
                    )
                )
            else:
                lines.append("  Not enough data to compute ratings.")
            return "\n".join(lines)
        evaluation_model = values["evaluation_model"]
        for entry in entries:
            suffix = " <-----" if entry["model"] == evaluation_model else ""
            lines.append(
                f"  {entry['model']} ({entry['n_battles']}){suffix}: "
                f"{entry['rating']:.1f} "
                f"[{entry['ci_low']:.1f}, {entry['ci_high']:.1f}]"
            )
        if values["mae_num_models"]:
            lines.append(
                f"MAE vs reference ELO ({values['mae_num_models']} arena models): "
                f"{values['mae_vs_reference']:.1f}"
            )
        else:
            lines.append("No overlapping arena models to compute MAE.")
        return "\n".join(lines)


def frozen_metric_inputs(
    requests: Sequence[MetricSpec],
    *,
    ratings: pd.DataFrame,
    methods: Sequence[RatingMethod],
    group_by: str | None = None,
) -> tuple[ConfiguredMetrics, dict[str, dict[str, object]]]:
    """Return configured metrics and their named runtime inputs.

    Each frozen metric receives its own method/model/rating rows and scope columns.
    Older manifests use the single release-wide group_by column.
    """
    from judgearena.benchmarks.scoring import build_metrics

    overrides = {
        method["name"]: {
            "fit_mode": "frozen",
            # Releases predating this field always resampled split_group.
            "bootstrap_group": method.get("bootstrap_group", "split_group"),
            "n_bootstraps": method["n_bootstraps"],
        }
        for method in methods
    }
    runtime = {
        method["name"]: {
            "reference_ratings": ratings.loc[ratings.method.eq(method["name"])],
            # Earlier releases fitted a single scope shared by all rating methods.
            "rating_scopes": (None, *method["breakdown_by"])
            if "breakdown_by" in method
            else (group_by,),
        }
        for method in methods
    }
    # The frozen fitter already returns the configured groups.
    requests = [
        request.model_copy(update={"breakdown_by": ()})
        if (request.name or request.metric) in overrides
        else request
        for request in requests
    ]
    return build_metrics(requests, parameter_overrides_by_metric=overrides), runtime
