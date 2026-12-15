"""Tests for the unified `judgearena` CLI dispatcher (model-driven CLI)."""

from __future__ import annotations

import pytest

from judgearena import cli as cli_module
from judgearena.config import RunConfig


@pytest.fixture
def capture_mains(monkeypatch):
    """Replace benchmark execution and logging with a config spy."""
    captured: dict[str, object] = {}

    def fake_run_benchmark(cfg: RunConfig) -> None:
        captured["module"] = "benchmark"
        captured["cfg"] = cfg

    monkeypatch.setattr(cli_module, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(cli_module, "run_benchmark", fake_run_benchmark)
    return captured


@pytest.mark.parametrize(
    "task",
    [
        "alpaca-eval",
        "arena-hard-v2.0",
        "m-arena-hard-v2.0-EU",
        "fluency-french",
        "mt-bench",
    ],
)
def test_task_dispatches_to_benchmark_registry(capture_mains, task: str):
    cli_module.cli(
        [
            "--task",
            task,
            "--model.name",
            "Dummy/A",
            "--model.baseline",
            "Dummy/B",
            "--judge.model",
            "Dummy/J",
        ]
    )
    assert capture_mains["module"] == "benchmark"
    cfg = capture_mains["cfg"]
    assert isinstance(cfg, RunConfig)
    assert cfg.task == task
    assert cfg.model.name == "Dummy/A"
    assert cfg.model.baseline == "Dummy/B"
    assert cfg.judge.model == "Dummy/J"


@pytest.mark.parametrize(
    "task",
    [
        "elo-comparia",
        "elo-lmarena-140k",
        "elo-lmarena-100k",
        "elo-lmarena",
    ],
)
def test_elo_task_dispatches(capture_mains, task: str):
    cli_module.cli(
        ["--task", task, "--model.name", "Dummy/X", "--judge.model", "Dummy/J"]
    )
    assert capture_mains["module"] == "benchmark"
    cfg = capture_mains["cfg"]
    assert isinstance(cfg, RunConfig)
    assert "elo" not in cfg.model_dump()
    assert cfg.resolved_task.spec.protocol.runner == "pairwise"
    assert cfg.model.name == "Dummy/X"


def test_config_path_dispatches_and_cli_overrides(tmp_path, capture_mains):
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text(
        "task: alpaca-eval\n"
        "model: {name: Dummy/A, baseline: Dummy/B}\n"
        "judge: {model: yaml-judge, swap_mode: both}\n"
    )
    cli_module.cli(
        [
            "--config_path",
            str(yaml_path),
            "--judge.model",
            "cli-judge",
            "--run.filters",
            '{"domain": ["math"], "difficulty": [2]}',
        ]
    )
    cfg = capture_mains["cfg"]
    assert cfg.judge.model == "cli-judge"  # CLI overrides YAML
    assert cfg.judge.swap_mode == "both"  # preserved from YAML
    assert cfg.run.filters == {"domain": ["math"], "difficulty": [2]}


def test_missing_task_errors(capture_mains):
    with pytest.raises(SystemExit):
        cli_module.cli(["--model.name", "Dummy/A", "--judge.model", "Dummy/J"])


def test_missing_judge_errors(capture_mains):
    with pytest.raises(SystemExit):
        cli_module.cli(
            [
                "--task",
                "alpaca-eval",
                "--model.name",
                "Dummy/A",
                "--model.baseline",
                "Dummy/B",
            ]
        )


def test_elo_requires_model_path(capture_mains):
    with pytest.raises(SystemExit, match="model.name is required"):
        cli_module.cli(["--task", "elo-comparia", "--judge.model", "Dummy/J"])


@pytest.mark.parametrize(
    "argument, expected",
    [("Dummy/B", "Dummy/B"), ('["Dummy/B","Dummy/C"]', ["Dummy/B", "Dummy/C"])],
)
def test_elo_accepts_named_baselines(capture_mains, argument, expected):
    cli_module.cli(
        [
            "--task",
            "elo-comparia",
            "--model.name",
            "Dummy/X",
            "--model.baseline",
            argument,
            "--judge.model",
            "Dummy/J",
        ]
    )
    assert capture_mains["cfg"].model.baseline == expected


def test_unknown_elo_task_errors(capture_mains):
    with pytest.raises(SystemExit, match="Unknown task"):
        cli_module.cli(
            ["--task", "elo-foo", "--model.name", "Dummy/X", "--judge.model", "Dummy/J"]
        )


def test_pairwise_without_native_baseline_requires_model_path_b(capture_mains):
    with pytest.raises(
        SystemExit, match="Set model.baseline to one model ID or a list of opponents"
    ):
        cli_module.cli(
            [
                "--task",
                "fluency-french",
                "--model.name",
                "Dummy/A",
                "--judge.model",
                "Dummy/J",
            ]
        )


@pytest.mark.parametrize(
    "task", ["alpaca-eval", "arena-hard-v0.1", "m-arena-hard-v2.0-EU", "mt-bench"]
)
def test_pairwise_allows_missing_model_path_b_with_native_baseline(capture_mains, task):
    cli_module.cli(
        ["--task", task, "--model.name", "Dummy/A", "--judge.model", "Dummy/J"]
    )
    cfg = capture_mains["cfg"]
    assert cfg.task == task
    assert cfg.model.baseline is None


def test_elo_forwards_optional_flags(capture_mains):
    cli_module.cli(
        [
            "--task",
            "elo-lmarena-140k",
            "--model.name",
            "Dummy/X",
            "--judge.model",
            "Dummy/J",
            "--run.filters",
            '{"lang": ["en", "fr"]}',
            "--run.sampling.group_by",
            "lang",
            "--run.sampling.per_group",
            "50",
            "--protocol.scoring.metrics",
            '[{"metric":"pairwise_win_rate"},{"metric":"bradley_terry","parameters":{"n_bootstraps":5,"baseline_model":"gpt-4o"}}]',
            "--run.seed",
            "7",
            "--protocol.judge.preference_temperature",
            "0.5",
            "--run.sampling.limit",
            "100",
            "--judge.prompt.preset",
            "default_with_explanation",
        ]
    )
    cfg = capture_mains["cfg"]
    assert "elo" not in cfg.model_dump()
    assert cfg.resolved_task.spec.protocol.runner == "pairwise"
    assert cfg.run.filters["lang"] == ["en", "fr"]
    assert cfg.run.sampling.group_by == "lang" and cfg.run.sampling.per_group == 50
    assert (
        cfg.resolved_task.spec.protocol.scoring.metrics[1].parameters["n_bootstraps"]
        == 5
    )
    assert cfg.run.seed == 7
    assert (
        cfg.resolved_task.spec.protocol.scoring.metrics[1].parameters["baseline_model"]
        == "gpt-4o"
    )
    assert cfg.preference_settings.preference_temperature == 0.5
    assert cfg.run.sampling.limit == 100
    assert cfg.judge.prompt.preset == "default_with_explanation"


def test_engine_kwargs_parsed_as_json(capture_mains):
    cli_module.cli(
        [
            "--task",
            "alpaca-eval",
            "--model.name",
            "Dummy/A",
            "--model.baseline",
            "Dummy/B",
            "--judge.model",
            "Dummy/J",
            "--model.engine_kwargs",
            '{"tensor_parallel_size": 4}',
        ]
    )
    cfg = capture_mains["cfg"]
    assert cfg.model.engine_kwargs == {"tensor_parallel_size": 4}


def test_judge_prompt_preset_is_forwarded(capture_mains):
    cli_module.cli(
        [
            "--task",
            "alpaca-eval",
            "--model.name",
            "Dummy/A",
            "--model.baseline",
            "Dummy/B",
            "--judge.model",
            "Dummy/J",
            "--judge.prompt.preset",
            "default_with_explanation",
        ]
    )
    cfg = capture_mains["cfg"]
    assert cfg.judge.prompt.preset == "default_with_explanation"


def test_custom_judge_prompt_files_are_forwarded(capture_mains, tmp_path):
    system_file = tmp_path / "system.txt"
    user_file = tmp_path / "user.txt"
    system_file.write_text("system prompt")
    user_file.write_text("user template")
    cli_module.cli(
        [
            "--task",
            "alpaca-eval",
            "--model.name",
            "Dummy/A",
            "--model.baseline",
            "Dummy/B",
            "--judge.model",
            "Dummy/J",
            "--judge.prompt.system_file",
            str(system_file),
            "--judge.prompt.user_file",
            str(user_file),
        ]
    )
    cfg = capture_mains["cfg"]
    assert cfg.judge.prompt.system_file == system_file
    assert cfg.judge.prompt.user_file == user_file
    assert cfg.judge.prompt.parser is None


def test_mt_bench_omits_prompt_preset_for_task_default(capture_mains):
    cli_module.cli(
        ["--task", "mt-bench", "--model.name", "Dummy/A", "--judge.model", "Dummy/J"]
    )
    cfg = capture_mains["cfg"]
    assert cfg.judge.prompt is None


def test_judge_side_kwargs_parsed_separately(capture_mains):
    cli_module.cli(
        [
            "--task",
            "arena-hard-v2.0",
            "--model.name",
            "Dummy/A",
            "--judge.model",
            "Dummy/J",
            "--generation.truncate_judge_input_chars",
            "80000",
            "--model.max_model_len",
            "32768",
            "--judge.max_model_len",
            "65536",
            "--model.engine_kwargs",
            '{"tensor_parallel_size": 1}',
            "--judge.engine_kwargs",
            '{"tensor_parallel_size": 4}',
        ]
    )
    cfg = capture_mains["cfg"]
    assert cfg.model.baseline is None
    assert cfg.generation.truncate_judge_input_chars == 80000
    assert cfg.model.max_model_len == 32768
    assert cfg.judge.max_model_len == 65536
    assert cfg.model.engine_kwargs == {"tensor_parallel_size": 1}
    assert cfg.judge.engine_kwargs == {"tensor_parallel_size": 4}
