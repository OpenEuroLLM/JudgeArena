"""WildBench conversations and saved model answers for shared judging."""

import json
import random

import pandas as pd
from datasets import get_dataset_config_names, load_dataset

from judgearena.datasets.data import CompletionData, validate_messages
from judgearena.datasets.registry import DatasetAdapter
from judgearena.tasks.schema import HuggingFaceDatasetSource


class WildBenchAdapter(DatasetAdapter):
    def _source(self, name: str) -> HuggingFaceDatasetSource:
        source = self.task.spec.dataset.sources.get(name)
        if not isinstance(source, HuggingFaceDatasetSource):
            raise ValueError(
                f"WildBench requires a Hugging Face dataset source named {name!r}."
            )
        return source

    def _load_examples(self):
        source = self._source("examples")
        return load_dataset(
            source.repo_id,
            source.config,
            revision=source.revision,
            split="test",
            cache_dir=str(self.source_dir / "datasets"),
        )

    def _output_models(self) -> list[str]:
        path = self.source_dir / "output-models.json"
        if path.exists():
            return json.loads(path.read_text())
        source = self._source("outputs")
        models = get_dataset_config_names(
            source.repo_id,
            revision=source.revision,
            cache_dir=str(self.source_dir / "datasets"),
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(models))
        return models

    def download(self) -> None:
        """Cache example rows; saved answers are downloaded when a model is selected."""
        self._load_examples()
        if "outputs" in self.task.spec.dataset.sources:
            self._output_models()

    def load_data(self) -> CompletionData:
        """Keep supplied history for generation and checklist text for the judge.

        ``examples`` selects the dataset/config; optional ``outputs`` holds saved
        answers in model-named configurations. Unknown models generate normally.
        """
        if self.task.spec.dataset.fields is not None:
            raise ValueError(
                "WildBench does not use dataset.fields; use a custom adapter for a different source schema."
            )
        records = self._load_examples()
        # Draw once per original example so filtering and reference expansion keep its order.
        rng = random.Random(42)
        rows = []
        for record in records:
            messages = [
                {"role": message["role"], "content": message["content"]}
                for message in record["conversation_input"]
            ]
            validate_messages(messages, ending="user")
            checklist = record["checklist"]
            if not isinstance(checklist, list) or not all(
                isinstance(item, str) for item in checklist
            ):
                raise ValueError("WildBench checklist must be a list of strings.")
            rows.append(
                {
                    **record,
                    "candidate_slot": "a" if rng.random() < 0.5 else "b",
                    "instruction_index": record["session_id"],
                    "instruction": messages[-1]["content"],
                    "messages": messages,
                    "history": "".join(
                        f"{message['role'].upper()}: {message['content']}\n\n"
                        for message in messages[:-1]
                    ),
                    "checklist": "".join(f"- {item}\n" for item in checklist),
                    "category": record["primary_tag"],
                }
            )

        loader = None
        if "outputs" in self.task.spec.dataset.sources:
            outputs = self._source("outputs")
            models = self._output_models()

            def loader(model):
                if model not in models:
                    return None
                answers = load_dataset(
                    outputs.repo_id,
                    model,
                    revision=outputs.revision,
                    split="train",
                    cache_dir=str(self.source_dir / "datasets"),
                )
                frame = pd.DataFrame(answers).rename(
                    columns={
                        "session_id": "instruction_index",
                        "output": "completion",
                        "primary_tag": "output_primary_tag",
                    }
                )
                frame["completion"] = frame["completion"].map(
                    lambda value: value[0] if isinstance(value, list) else value
                )
                return frame.assign(model=model)

        return CompletionData.from_frames(
            pd.DataFrame(rows), model_output_loader=loader
        )
