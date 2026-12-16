"""Serializable reports for configured battle metrics."""

from __future__ import annotations

import abc
import json
from pathlib import Path
from typing import TYPE_CHECKING

from judgearena.constants import REPORT_SCHEMA_VERSION

if TYPE_CHECKING:
    from judgearena.benchmarks.scoring import ConfiguredMetrics

from pydantic import BaseModel, ConfigDict, Field, computed_field


class Report(BaseModel, abc.ABC):
    """A metric report that renders, serializes, and saves itself."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        populate_by_name=True,
        protected_namespaces=(),
        use_attribute_docstrings=True,
    )

    @computed_field
    @property
    def schema_version(self) -> str:
        return REPORT_SCHEMA_VERSION

    @computed_field
    @property
    def report_type(self) -> str:
        return type(self).__name__

    @abc.abstractmethod
    def render(self, metrics: ConfiguredMetrics = ()) -> None: ...

    def to_dict(self) -> dict:
        return self.model_dump(exclude_none=True)

    def save(
        self,
        path: str | Path,
        *,
        model: str | None = None,
        artifacts: dict[str, str] | None = None,
        files: dict[str, str] | None = None,
    ) -> Path:
        """Save the report with optional run artifacts and their checksums."""
        from judgearena.artifacts import to_jsonable

        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_dict()
        if model is not None:
            payload["model"] = model
        if artifacts is not None:
            payload["artifacts"] = artifacts
        if files is not None:
            payload["files"] = files
        output.write_text(json.dumps(to_jsonable(payload), indent=2) + "\n")
        return output


class BattleReport(Report):
    """Metric results for pairwise and MT-Bench evaluations."""

    task: str
    model_a: str
    model_b: str
    judge_model: str
    metrics: dict[str, dict[str, object]]
    swap_mode: str | None = None
    result_folder: str | None = None
    preferences: list = Field(default_factory=list)
    metadata: dict = Field(default_factory=dict)

    def render(self, metrics: ConfiguredMetrics = ()) -> None:
        from judgearena.benchmarks.scoring import render_metrics

        print("\n" + "=" * 60)
        print("🏆 MODEL BATTLE RESULTS 🏆".center(60))
        print(f"📊 Task: {self.task}")
        print(f"🤖 Competitors: Model A: {self.model_a} vs Model B: {self.model_b}")
        print(f"⚖️ Judge: {self.judge_model}")
        print("📈 Metrics:")
        print(render_metrics(self.metrics, metrics))
        if self.result_folder:
            print(f"📁 Results: {self.result_folder}")
        print("=" * 60 + "\n")


class ComparisonReport(Report):
    """Configured metrics for one model evaluated against a comparison graph."""

    task: str
    judge_model: str
    metrics: dict[str, dict[str, object]]
    num_battles: int
    model_name: str
    sampling_metadata: dict[str, object]

    def render(self, metrics: ConfiguredMetrics = ()) -> None:
        from judgearena.benchmarks.scoring import render_metrics

        print(f"\n=== Results for {self.model_name} ===")
        print(f"Task: {self.task} | Judge: {self.judge_model}")
        print(render_metrics(self.metrics, metrics))


class MetaEvalReport(Report):
    """Configured metrics and run context for judge meta-evaluation."""

    task: str
    judge_model: str
    prompt_preset: str
    top_models: list[str]
    n_sampled_battles: int
    swap_mode: str
    metrics: dict[str, dict[str, object]]

    def render(self, metrics: ConfiguredMetrics = ()) -> None:
        from judgearena.benchmarks.scoring import render_metrics

        print(f"\n=== Meta-eval: {self.task} ===")
        print(f"Judge: {self.judge_model}")
        print(
            (f"Models: {len(self.top_models)} | " if self.top_models else "")
            + f"Sampled battles: {self.n_sampled_battles} | "
            f"Swap mode: {self.swap_mode}"
        )
        print(render_metrics(self.metrics, metrics))


class AnnotationReport(Report):
    """Metric results for independently annotated dataset rows or answers."""

    task: str
    model: str | None = None
    judge_model: str
    metrics: dict[str, dict[str, object]]
    num_samples: int
    metadata: dict
    result_folder: str

    def render(self, metrics: ConfiguredMetrics = ()) -> None:
        from judgearena.benchmarks.scoring import render_metrics

        subject = (
            f"{self.model} on {self.task}" if self.model is not None else self.task
        )
        print(f"\n{subject}: {self.num_samples} samples judged by {self.judge_model}")
        print(render_metrics(self.metrics, metrics))
        print(f"Results: {self.result_folder}")
