"""NVIDIA HelpSteer validation examples for scoring judges."""

import pandas as pd

from judgearena.datasets._arena import declared_source_files
from judgearena.datasets.data import CompletionData
from judgearena.datasets.registry import DatasetAdapter


class HelpSteer2Adapter(DatasetAdapter):
    def download(self) -> None:
        declared_source_files(self.task)

    def load_data(self) -> CompletionData:
        """Keep each rated response, including repeated prompts."""
        (path,) = declared_source_files(self.task)
        rows = pd.read_json(path, lines=True).rename(
            columns={"prompt": "instruction", "response": "completion"}
        )
        return CompletionData.from_frames(rows.rename_axis("instruction_index"))
