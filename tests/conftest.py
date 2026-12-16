from contextlib import ExitStack
from unittest.mock import patch

import pytest


@pytest.fixture
def isolated_task_registries():
    from judgearena.benchmarks.scoring import _METRIC_TYPES
    from judgearena.datasets.registry import _DATASETS
    from judgearena.prompts.parsing import JUDGE_PARSERS
    from judgearena.prompts.registry import PRESETS
    from judgearena.utils.extensions import load_task_components

    # Register packaged components before taking the snapshots restored at teardown.
    load_task_components()
    with ExitStack() as stack:
        for registry in (PRESETS, JUDGE_PARSERS, _DATASETS, _METRIC_TYPES):
            stack.enter_context(patch.dict(registry))
        yield


@pytest.fixture
def replay_judge(tmp_path, monkeypatch):
    """Run a judge on local examples and require identical leaderboard results offline."""
    import json

    from judgearena.benchmarks.runner import run_benchmark
    from judgearena.config import PreparationConfig, RunConfig
    from judgearena.datasets import load_task_data
    from judgearena.leaderboard.evaluate import evaluate_release
    from judgearena.leaderboard.release import prepare_release
    from judgearena.leaderboard.settings import LeaderboardSettings
    from judgearena.models import PreparedModel

    monkeypatch.setattr(
        "judgearena.datasets._arena.snapshot_download", lambda **kw: str(tmp_path)
    )

    def replay(task, judge, **settings):
        cache = tmp_path / "cache"
        cfg = RunConfig(
            task=task,
            judge={"model": judge, **settings},
            run={"store_root": str(cache)},
        )
        data = load_task_data(cfg.resolved_task)
        direct = run_benchmark(cfg, data=data, output_dir=tmp_path / "direct")
        metrics = json.loads(direct.read_text())["metrics"]
        monkeypatch.setattr(
            PreparedModel, "materialize", lambda *a, **kw: pytest.fail("cache miss")
        )
        release, output = tmp_path / "release", tmp_path / "output"
        prepare_release(
            PreparationConfig(task=task, judge=settings),
            LeaderboardSettings(version="v1"),
            release,
            data=data,
        )
        evaluate_release(
            release,
            {"name": judge},
            output,
            store_root=cache,
            collection=tmp_path / "collection",
        )
        report = json.loads((output / "results.json").read_text())
        assert report["model"] == judge
        assert report["metrics"] == metrics
        return data, metrics

    return replay
