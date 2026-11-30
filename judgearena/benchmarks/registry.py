"""Registry of benchmark task names and their runners."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol

from judgearena.tasks.registry import get_packaged_task
from judgearena.tasks.schema import ResolvedTaskSpec

if TYPE_CHECKING:
    from judgearena.config import RunConfig
    from judgearena.datasets.data import CompletionData


class BenchmarkRunner(Protocol):
    """Callable implemented by a benchmark-specific evaluation module."""

    def __call__(
        self,
        cfg: RunConfig,
        task: ResolvedTaskSpec | None,
        /,
        *,
        data: CompletionData | None = None,
        output_dir: str | None = None,
        **runner_options,
    ) -> object: ...


@dataclass(frozen=True)
class BenchmarkAdapter:
    """Pair a runner with the functions that save and restore its prepared inputs."""

    name: str
    runner: BenchmarkRunner
    prepare_inputs: Callable[..., tuple[RunConfig, dict]]
    read_inputs: Callable[..., tuple[CompletionData | None, dict]]


@dataclass(frozen=True)
class ResolvedBenchmark:
    """Runner selection and the task definition resolved during dispatch."""

    adapter: BenchmarkAdapter
    task: ResolvedTaskSpec


def benchmark_adapters() -> tuple[BenchmarkAdapter, ...]:
    """Return registered benchmark implementations."""
    from judgearena.artifacts.prepared import prepare_answer_inputs, read_answer_inputs
    from judgearena.benchmarks.evaluation import run_evaluation
    from judgearena.benchmarks.meta_eval.runner import (
        read_meta_inputs,
        run_meta_eval,
        save_meta_inputs,
    )

    return (
        BenchmarkAdapter(
            "meta_eval", run_meta_eval, save_meta_inputs, read_meta_inputs
        ),
        BenchmarkAdapter(
            "pairwise", run_evaluation, prepare_answer_inputs, read_answer_inputs
        ),
        BenchmarkAdapter(
            "single_answer", run_evaluation, prepare_answer_inputs, read_answer_inputs
        ),
    )


def benchmark_runner_names() -> frozenset[str]:
    """Return runner IDs owned by the benchmark registry."""
    return frozenset(adapter.name for adapter in benchmark_adapters())


def resolve_benchmark(task: str | ResolvedTaskSpec) -> ResolvedBenchmark:
    """Select the runner declared by a resolved task or packaged task name."""
    resolved = get_packaged_task(task) if isinstance(task, str) else task
    if resolved is None:
        raise ValueError(f"Unknown task {task!r}.")
    runner_id = resolved.spec.protocol.runner
    for adapter in benchmark_adapters():
        if adapter.name == runner_id:
            return ResolvedBenchmark(adapter=adapter, task=resolved)
    raise ValueError(
        f"Task {resolved.task!r} selects unavailable runner {runner_id!r}."
    )
