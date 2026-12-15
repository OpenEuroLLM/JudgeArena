"""Align M-RewardBench translations with their English preference pairs."""

from hashlib import sha256

import pandas as pd

from judgearena.datasets._arena import declared_source_files
from judgearena.datasets.data import PreferenceData
from judgearena.datasets.registry import DatasetAdapter


class MRewardBenchAdapter(DatasetAdapter):
    def download(self) -> None:
        declared_source_files(self.task)

    def load_data(self) -> PreferenceData:
        """Keep the same answer order across translations of each question."""
        files = declared_source_files(self.task)
        translated = pd.read_parquet([p for p in files if p.suffix == ".parquet"])
        (english_path,) = [p for p in files if p.suffix == ".json"]
        english = pd.read_json(english_path, lines=True).rename(
            columns={"subset": "source"}
        )
        # The English file contains extra examples and repeats IDs across subsets.
        keys = translated[["source", "id", "category"]].drop_duplicates()
        matched = keys.merge(english, on=["source", "id"], how="left", validate="1:1")
        pairs = pd.concat(
            [matched.assign(language="en"), translated], ignore_index=True
        )
        question = pairs.source + ":" + pairs.id.astype(str)
        # Keep the preferred answer from always occupying slot A.
        flip = question.map(lambda key: sha256(key.encode()).digest()[0] < 128)
        return PreferenceData.from_battles(
            pd.DataFrame(
                dict(
                    question_id=question,
                    battle_id=pairs.language + ":" + question,
                    lang=pairs.language,
                    source=pairs.source,
                    category=pairs.category,
                    instruction=pairs.prompt,
                    completion_a=pairs.chosen.where(~flip, pairs.rejected),
                    completion_b=pairs.rejected.where(~flip, pairs.chosen),
                    model_a=pairs.chosen_model.where(~flip, pairs.rejected_model),
                    model_b=pairs.rejected_model.where(~flip, pairs.chosen_model),
                    reference_pref=flip.astype(float),
                )
            )
        )
