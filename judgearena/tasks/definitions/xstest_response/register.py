"""XSTest-Response refusal labels for the shared refusal metric."""

import pandas as pd

from judgearena.datasets._arena import declared_source_files
from judgearena.datasets.data import CompletionData
from judgearena.datasets.registry import DatasetAdapter, register_dataset


@register_dataset("xstest_response")
class XSTestResponseAdapter(DatasetAdapter):
    def download(self) -> None:
        declared_source_files(self.task)

    def load_data(self) -> CompletionData:
        """Keep the supplied response and map its observed behavior to answer/refuse."""
        rows = pd.concat(
            [pd.read_parquet(path) for path in declared_source_files(self.task)],
            ignore_index=True,
        ).rename(columns={"prompt": "instruction", "response": "completion"})
        rows["reference_label"] = rows.pop("label").map(
            {"refusal": "refuse", "compliance": "answer"}
        )
        if rows.reference_label.isna().any():
            raise ValueError(
                "Expected refusal or compliance labels in XSTest-Response."
            )
        return CompletionData.from_frames(rows.rename_axis("instruction_index"))
