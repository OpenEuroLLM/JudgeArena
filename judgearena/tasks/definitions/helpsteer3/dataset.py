"""NVIDIA HelpSteer validation examples for scoring judges."""

import numpy as np
import pandas as pd

from judgearena.datasets._arena import declared_source_files
from judgearena.datasets.data import PreferenceData, validate_messages
from judgearena.datasets.registry import DatasetAdapter


class HelpSteer3Adapter(DatasetAdapter):
    def download(self) -> None:
        declared_source_files(self.task)

    def load_data(self) -> PreferenceData:
        """Negative preferences favor response 1. Retain strength for later analysis."""
        (path,) = declared_source_files(self.task)
        rows = pd.read_json(path, lines=True)
        for history in rows.context:
            validate_messages(history, ending="user")
        return PreferenceData.from_battles(
            pd.DataFrame(
                dict(
                    instruction=rows.context.map(
                        lambda history: "\n".join(
                            f"{m['role']}: {m['content']}" for m in history
                        )
                    ),
                    completion_a=rows.response1,
                    completion_b=rows.response2,
                    reference_pref=(np.sign(rows.overall_preference) + 1) / 2,
                    overall_preference=rows.overall_preference,
                    domain=rows.domain,
                    lang=rows.language.where(rows.domain.ne("code"), "english"),
                    programming_language=rows.language.where(rows.domain.eq("code")),
                )
            )
        )
