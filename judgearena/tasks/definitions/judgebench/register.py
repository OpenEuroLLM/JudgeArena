"""JudgeBench correctness pairs and vote aggregation."""

import json

import numpy as np
import pandas as pd

from judgearena.benchmarks.scoring import register_metric
from judgearena.datasets._arena import declared_source_files
from judgearena.datasets.data import PreferenceData, normalize_preferences
from judgearena.datasets.registry import DatasetAdapter, register_dataset


@register_dataset("judgebench")
class JudgeBenchAdapter(DatasetAdapter):
    def download(self) -> None:
        declared_source_files(self.task)

    def load_data(self) -> PreferenceData:
        """Both responses come from the same model. Each pair has one correct answer."""
        pairs = pd.concat(
            [
                pd.read_json(path, lines=True).assign(split=path.stem.split("-")[0])
                for path in declared_source_files(self.task)
            ],
            ignore_index=True,
        ).rename(
            columns={
                "question": "instruction",
                "pair_id": "battle_id",
                "response_A": "completion_a",
                "response_B": "completion_b",
                "label": "winner",
            }
        )
        return PreferenceData.from_battles(
            normalize_preferences(pairs, self.task.spec.dataset.outcome_preferences)
        )


@register_metric("judgebench_accuracy")
class JudgeBenchAccuracy:
    required_columns = ("battle_id", "sampled", "reference_pref", "pref")

    def calculate(self, rows: pd.DataFrame) -> dict[str, object]:
        """A correct vote must outweigh incorrect votes across both presentation orders."""
        pairs = rows.loc[rows.sampled & rows.reference_pref.notna()]
        votes = np.sign((pairs.pref - 0.5) * (pairs.reference_pref - 0.5))
        correct = votes.groupby(pairs.battle_id).sum().gt(0)
        return {
            "n": len(correct),
            "accuracy": float(correct.mean()) if len(correct) else None,
            "num_unparsed": int(pairs.pref.isna().sum()),
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        return json.dumps(result)
