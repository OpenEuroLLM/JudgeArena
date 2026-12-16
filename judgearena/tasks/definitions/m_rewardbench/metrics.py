"""Compare judgments of the same question across translations."""

import json
from dataclasses import dataclass

import pandas as pd

from judgearena.benchmarks.meta_eval.scoring import (
    _cohen_kappa,
    aggregate_battle_preferences,
    preference_classes,
)


@dataclass(frozen=True)
class MultilingualConsistencyMetric:
    """Compare complete votes with the reference language on matched questions."""

    reference_language: str = "en"
    tie_tolerance: float = 0.01
    required_columns = (
        "battle_id",
        "question_id",
        "lang",
        "sampled",
        "orientation",
        "reference_pref",
        "pref",
    )

    def __post_init__(self) -> None:
        if not 0 <= self.tie_tolerance < 0.5:
            raise ValueError("tie_tolerance must be in [0, 0.5).")

    def calculate(self, rows: pd.DataFrame) -> dict[str, object]:
        selected = rows.loc[rows.sampled & rows.reference_pref.notna()]
        votes = aggregate_battle_preferences(selected)
        pairs = selected[
            ["battle_id", "question_id", "lang", "reference_pref"]
        ].drop_duplicates()
        pairs = pairs.merge(votes, on="battle_id", validate="one_to_one")
        # Orient every translation toward the preferred response before comparing votes.
        valid = pairs.pref.notna()
        scores = pairs.loc[valid, "pref"]
        aligned = scores.where(pairs.loc[valid, "reference_pref"].eq(0), 1 - scores)
        pairs.loc[valid, "vote"] = preference_classes(aligned, self.tie_tolerance)
        table = pairs.pivot(index="question_id", columns="lang", values="vote")
        groups = []
        for lang, group in pairs.groupby("lang"):
            if lang == self.reference_language:
                continue
            matched = table.reindex(
                index=group.question_id, columns=[self.reference_language, lang]
            ).dropna()
            values = {
                "n_matched": len(matched),
                "matched_coverage": len(matched) / len(group),
            }
            if len(matched):
                reference, translated = matched[self.reference_language], matched[lang]
                values.update(
                    cohen_kappa=_cohen_kappa(
                        reference.to_numpy(), translated.to_numpy()
                    ),
                    agreement=float(translated.eq(reference).mean()),
                    reversal_rate=float((translated - reference).abs().eq(2).mean()),
                    accuracy_delta=float(
                        translated.eq(0).mean() - reference.eq(0).mean()
                    ),
                )
            groups.append({"group": lang, "values": values})
        return {
            "reference_language": self.reference_language,
            "groups": {"lang": groups},
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        return json.dumps(result)
