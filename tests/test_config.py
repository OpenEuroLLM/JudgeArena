from dataclasses import replace
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import judgearena.config as config_module
from judgearena import cli as cli_module
from judgearena.benchmarks import execution as execution_module
from judgearena.config import (
    PreparationConfig,
    RunConfig,
    build_run_config,
    dump_config,
    load_config,
)
from judgearena.prompts.registry import resolve_run_judge_prompt
from judgearena.tasks.registry import get_packaged_task


@pytest.mark.parametrize("override", [None, 0.8])
def test_supplied_task_owns_defaults_and_prompt(override, monkeypatch):
    task = get_packaged_task("alpaca-eval")
    spec = task.spec.model_dump()
    spec["task"] = "custom-task"
    spec["sampling"] = {"method": "random", "limit": 10}
    spec["protocol"]["judge"].update(
        default_temperature=0.2, default_prompt_preset="default"
    )
    task = replace(task, spec=type(task.spec).model_validate(spec))
    monkeypatch.setattr(
        config_module,
        "get_packaged_task",
        lambda _: pytest.fail("task was looked up again"),
    )
    judge = {"model": "Dummy/j"}
    if override is not None:
        judge["temperature"] = override
    cfg = RunConfig(
        task="custom-task", resolved_task=task, model={"name": "Dummy/a"}, judge=judge
    )
    assert cfg.judge.temperature == (0.2 if override is None else override)
    assert (
        resolve_run_judge_prompt(cfg.resolved_task, cfg.judge).preset_name == "default"
    )
    assert cfg.model_dump()["resolved_task"]["spec"]["task"] == "custom-task"

    spec["protocol"]["judge"]["default_temperature"] = 0.4
    assert cfg.run.sampling.limit == 10
    spec["sampling"]["limit"] = 20
    updated = replace(task, spec=type(task.spec).model_validate(spec))
    rebound = cfg.for_task(updated)
    assert rebound.run.sampling.limit == 20
    assert rebound.judge.temperature == (0.4 if override is None else override)
    assert cfg.judge.temperature == (0.2 if override is None else override)


def _base_generate() -> dict:
    return {
        "task": "alpaca-eval",
        "model": {"name": "Dummy/a", "baseline": "Dummy/b"},
        "judge": {"model": "Dummy/j"},
    }


def _base_elo() -> dict:
    return {
        "task": "elo-comparia",
        "model": {"name": "Dummy/m"},
        "judge": {"model": "Dummy/j"},
    }


def test_generate_config_constructs():
    cfg = RunConfig(**_base_generate())
    assert cfg.task == "alpaca-eval"
    assert cfg.model.name == "Dummy/a"
    assert cfg.judge.model == "Dummy/j"
    assert "elo" not in cfg.model_dump()


def test_store_root_defaults_to_xdg_cache_home(monkeypatch, tmp_path):
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))

    cfg = RunConfig(**_base_generate())

    assert cfg.run.store_root == str(tmp_path / "judgearena")


def test_store_root_defaults_to_user_cache(monkeypatch):
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)

    cfg = RunConfig(**_base_generate())

    assert cfg.run.store_root == str(Path.home() / ".cache" / "judgearena")


def test_store_root_null_disables_cache_from_cli():
    cfg = build_run_config(
        [
            "--task",
            "alpaca-eval",
            "--model.name",
            "Dummy/a",
            "--model.baseline",
            "Dummy/b",
            "--judge.model",
            "Dummy/j",
            "--run.store_root",
            "null",
        ]
    )

    assert cfg.run.store_root is None
    assert execution_module.build_completion_cache(cfg) is None
    assert execution_module.build_judgement_cache(cfg) is None


def test_unknown_judge_field_is_rejected():
    data = _base_generate()
    data["judge"]["prompt_presett"] = "default"

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        RunConfig(**data)


@pytest.mark.parametrize(
    "prompt",
    [
        {"preset": "default", "user_file": "rubric.txt"},
        {"preset": "default", "parser": "json-score"},
        {"user_file": "rubric.txt", "options": {"rubric": "rubric.yaml"}},
        {"system_file": "system.txt"},
    ],
)
def test_prompt_selection_rejects_conflicting_sources(prompt):
    from judgearena.config import JudgePromptSpec

    with pytest.raises(ValidationError):
        JudgePromptSpec(**prompt)


def _registered_task(
    task_id: str,
    *,
    default_swap_mode: str = "both",
    default_temperature: float | None = 0.25,
    default_max_out_tokens: int | None = 4096,
    default_top_logprobs: int | None = 5,
):
    task = get_packaged_task("alpaca-eval")
    spec = task.spec.model_dump()
    spec["task"] = task_id
    spec["protocol"].update(
        baseline=None,
        generation={
            "mode": "multi_turn_chat",
            "default_max_out_tokens": 1024,
            "default_seed": 7,
        },
        judge={
            "default_prompt_preset": "default",
            "default_swap_mode": default_swap_mode,
            "default_temperature": default_temperature,
            "default_max_out_tokens": default_max_out_tokens,
            "default_top_logprobs": default_top_logprobs,
        },
    )
    return replace(task, spec=type(task.spec).model_validate(spec))


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, ("both", 0.25, 4096, 5)),
        (
            {
                "swap_mode": "random",
                "temperature": None,
                "max_out_tokens": 512,
                "top_logprobs": 2,
            },
            ("random", None, 512, 2),
        ),
    ],
)
def test_registered_task_judge_defaults_preserve_explicit_overrides(
    monkeypatch, overrides, expected
):
    monkeypatch.setattr(
        config_module, "get_packaged_task", lambda _task: _registered_task(_task)
    )
    data = _base_generate()
    data["task"] = "yaml-task"
    data["judge"].update(overrides)

    cfg = RunConfig(**data)

    assert (
        cfg.judge.swap_mode,
        cfg.judge.temperature,
        cfg.judge.max_out_tokens,
        cfg.judge.top_logprobs,
    ) == expected


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({}, (1024, 7, 1024, 7)),
        (
            {
                "engine_kwargs": {"max_tokens": "64", "seed": 0},
                "baseline_engine_kwargs": {"max_tokens": "32", "seed": 1},
                "baseline_seed": 2,
            },
            (64, 0, 32, 2),
        ),
        (
            {
                "max_out_tokens": 128,
                "seed": 0,
                "engine_kwargs": {"max_tokens": 64, "seed": 1},
            },
            (128, 0, 128, 0),
        ),
        ({"seed": None, "baseline_seed": None}, (1024, None, 1024, None)),
    ],
)
def test_generation_settings_prefer_dedicated_then_engine_then_task(
    monkeypatch, overrides, expected
):
    monkeypatch.setattr(
        config_module, "get_packaged_task", lambda _task: _registered_task(_task)
    )
    data = _base_generate()
    data["model"].update(overrides)
    cfg = RunConfig(**data)
    model = cfg.model.evaluated_generation_kwargs()
    baseline = cfg.model.baseline_generation_kwargs()

    assert (
        model["max_tokens"],
        model.get("seed"),
        baseline["max_tokens"],
        baseline.get("seed"),
    ) == expected
    assert type(model["max_tokens"]) is int


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        ({"engine_kwargs": {"max_tokens": "64"}}, (0.5, 64, 3)),
        (
            {
                "temperature": 0.0,
                "top_logprobs": 0,
                "engine_kwargs": {"temperature": 0.7, "top_logprobs": 2},
            },
            (0.0, 128, 0),
        ),
    ],
)
def test_judge_settings_include_inherited_engine_kwargs(
    monkeypatch, overrides, expected
):
    monkeypatch.setattr(
        config_module, "get_packaged_task", lambda _task: _registered_task(_task)
    )
    monkeypatch.setattr(execution_module, "prepare_model", lambda **kwargs: kwargs)
    data = _base_generate()
    data["model"]["engine_kwargs"] = {
        "temperature": 0.5,
        "max_tokens": 128,
        "top_logprobs": 3,
    }
    data["judge"].update(model="VLLM/j", **overrides)

    kwargs = execution_module.build_judge(RunConfig(**data), default_temperature=0.3)

    assert (
        kwargs["temperature"],
        kwargs["max_tokens"],
        kwargs["top_logprobs"],
    ) == expected
    assert type(kwargs["max_tokens"]) is int


@pytest.mark.parametrize(
    ("task", "judge_model", "expected"),
    [
        ("alpaca-eval", "OpenRouter/j", (1, None, None, None)),
        ("alpaca-eval", "VLLM/j", (128, 2, None, None)),
        ("mt-bench", "OpenRouter/j", (128, 2, None, None)),
        ("alpaca-eval", "VLLM/Qwen3-fp8", (128, 2, 512, "fp8")),
        ("mt-bench", "VLLM/Qwen3-fp8", (128, 2, None, None)),
    ],
)
def test_judge_engine_inheritance_matches_the_runner(
    monkeypatch, task, judge_model, expected
):
    data = _base_generate()
    data["task"] = task
    data["model"]["engine_kwargs"] = {"max_tokens": 128, "tensor_parallel_size": 2}
    data["judge"]["model"] = judge_model
    monkeypatch.setattr(execution_module, "prepare_model", lambda **kwargs: kwargs)

    cfg = RunConfig(**data)
    kwargs = execution_module.build_judge(cfg)

    assert cfg.judge.max_out_tokens == kwargs["max_tokens"] == expected[0]
    assert (
        kwargs["max_tokens"],
        kwargs.get("tensor_parallel_size"),
        kwargs.get("thinking_token_budget"),
        kwargs.get("kv_cache_dtype"),
    ) == expected


@pytest.mark.parametrize("role", ["model", "judge"])
def test_engine_max_tokens_must_be_a_valid_token_limit(role):
    data = _base_generate()
    data["task"] = "mt-bench"
    data[role]["engine_kwargs"] = {"max_tokens": None}

    with pytest.raises(ValidationError, match="max_out_tokens"):
        RunConfig(**data)


@pytest.mark.parametrize(
    ("task", "generation", "expected"),
    [
        ("arena-hard-v2.0", {}, None),
        ("arena-hard-v2.0-ja", {}, 8192),
        ("arena-hard-v2.0-ja", {"truncate_all_input_chars": None}, None),
    ],
)
def test_generation_truncation_defaults_preserve_explicit_overrides(
    task, generation, expected
):
    data = _base_generate()
    data.update(task=task, generation=generation)

    assert RunConfig(**data).generation.truncate_all_input_chars == expected


def test_elo_config_keeps_defaults_implicit_until_task_resolution():
    cfg = RunConfig(**_base_elo())
    assert "elo" not in cfg.model_dump()
    assert cfg.resolved_task.spec.protocol.runner == "pairwise"
    assert cfg.resolved_task.spec.protocol.scoring.metrics[1].parameters["soft"] is True
    assert cfg.preference_settings.preference_temperature == 0.3
    assert cfg.resolved_task.spec.protocol.baseline.strategy == "recorded_opponents"


def test_legacy_elo_file_and_cli_preserve_joint_defaults(tmp_path, caplog):
    path = tmp_path / "config.yaml"
    old = {**_base_elo(), "elo": {"languages": ["fr"], "n_bootstraps": 7}}
    path.write_text(yaml.safe_dump(old))
    cfg = build_run_config(
        [
            "--config",
            str(path),
            "--elo.languages",
            "en,de",
            "--generation.n_instructions=12",
        ]
    )
    assert cfg.run.filters["lang"] == ["en", "de"]
    assert cfg.run.sampling.limit == 12
    params = cfg.resolved_task.spec.protocol.scoring.metrics[-1].parameters
    assert params["fit_mode"] == "joint" and params["reference_min_battles"] == 500
    assert params["n_bootstraps"] == 7 and params["soft"]
    assert "Use run.filters.lang" in caplog.text
    assert yaml.safe_load(path.read_text()) == old


def test_graph_config_and_cli_overrides(tmp_path, monkeypatch):
    data = _base_elo()
    task = get_packaged_task(data["task"])
    spec = task.spec.model_dump()
    spec["sampling"] = {"minimum_comparisons": 20, "method": "random", "limit": 100}
    task = replace(task, spec=type(task.spec).model_validate(spec))
    monkeypatch.setattr(config_module, "get_packaged_task", lambda _: task)
    data.update(
        run={"sampling": {"limit": 7}},
        protocol={
            "judge": {"preference_temperature": 0.7},
            "scoring": {
                "metrics": [
                    {
                        "metric": "bradley_terry",
                        "parameters": {"soft": False, "n_bootstraps": 0},
                    }
                ]
            },
        },
    )
    config = tmp_path / "run.yaml"
    config.write_text(yaml.safe_dump(data))
    cfg = build_run_config(
        [
            "--config",
            str(config),
            "--run.sampling.limit",
            "11",
            "--protocol.judge.preference_temperature",
            "0.8",
        ]
    )
    assert cfg.run.sampling.method == "random" and cfg.run.sampling.limit == 11
    assert cfg.run.sampling.minimum_comparisons == 20
    assert load_config(config).run.sampling.limit == 7
    typed = config_module.RunArgs(sampling=config_module.SamplingArgs(limit=11))
    assert RunConfig(**_base_elo(), run=typed).run.sampling == cfg.run.sampling
    dump_config(cfg, config)
    assert load_config(config).run.sampling == cfg.run.sampling
    assert cfg.preference_settings.preference_temperature == 0.8
    assert (
        cfg.resolved_task.spec.protocol.scoring.metrics[0].parameters["soft"] is False
    )
    data["elo"] = {"n_bootstraps": 5}
    with pytest.raises(ValidationError, match="elo"):
        RunConfig(**data)
    config.write_text(yaml.safe_dump(data))
    with pytest.raises(ValueError, match="elo"):
        load_config(config)


def test_elo_requires_model_path():
    data = _base_elo()
    data["model"] = {}
    with pytest.raises(ValidationError):
        RunConfig(**data)


def test_elo_block_rejected_on_generate_task():
    data = _base_generate()
    data["elo"] = {"n_bootstraps": 5}
    with pytest.raises(ValidationError):
        RunConfig(**data)


def test_generate_requires_model_b_without_native_baseline():
    data = _base_generate()
    data["task"] = "no-baseline-task"  # task with no native baseline
    data["model"] = {"name": "Dummy/a"}  # no path_b
    with pytest.raises(ValidationError):
        RunConfig(**data)


def test_unknown_elo_task_rejected():
    data = _base_elo()
    data["task"] = "elo-nope"
    with pytest.raises(ValidationError):
        RunConfig(**data)


def test_generate_requires_model_path():
    data = _base_generate()
    data["model"] = {"baseline": "Dummy/b"}  # no path
    with pytest.raises(ValidationError):
        RunConfig(**data)


def test_frozen_judge_keeps_release_engine_and_template_on_replay(tmp_path):
    release = PreparationConfig(
        task="alpaca-eval",
        model={
            "engine_kwargs": {"tensor_parallel_size": 2},
            "chat_template": "original",
        },
        judge={"model": "VLLM/judge"},
    )
    expected = release.judge_model_kwargs()
    assert (
        expected["tensor_parallel_size"] == 2
        and expected["chat_template"] == "original"
    )
    submitted = RunConfig(
        task=release.task,
        model={
            "name": "candidate",
            "engine_kwargs": {"tensor_parallel_size": 4, "gpu_memory_utilization": 0.4},
            "chat_template": "candidate template",
        },
        judge=release.frozen_judge(),
    )
    path = tmp_path / "run.yaml"
    dump_config(submitted, path)
    assert load_config(path).judge_model_kwargs() == expected


def test_load_config_from_yaml(tmp_path):
    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text(
        "task: alpaca-eval\n"
        "model:\n"
        "  name: Dummy/a\n"
        "  baseline: Dummy/b\n"
        "  max_out_tokens: 4096\n"
        "judge:\n"
        "  model: Dummy/j\n"
        "  prompt:\n"
        "    preset: default_with_explanation\n"
        "run:\n"
        "  sampling: {limit: 10}\n"
    )
    cfg = load_config(yaml_path)
    assert cfg.model.name == "Dummy/a"
    assert cfg.model.max_out_tokens == 4096
    assert (
        resolve_run_judge_prompt(cfg.resolved_task, cfg.judge).preset_name
        == "default_with_explanation"
    )
    assert cfg.run.sampling.limit == 10


def test_dump_config_round_trips_custom_prompt_paths(tmp_path):
    system_file = tmp_path / "system.txt"
    user_file = tmp_path / "user.txt"
    system_file.write_text("Judge carefully.")
    user_file.write_text(
        "Instruction: {instruction}\nA: {completion_a}\nB: {completion_b}"
    )
    cfg = RunConfig(
        task="alpaca-eval",
        model={"name": "Dummy/a", "baseline": "Dummy/b"},
        judge={
            "model": "Dummy/j",
            "prompt": {
                "system_file": system_file,
                "user_file": user_file,
                "parser": "score",
            },
        },
    )
    config_path = tmp_path / "resolved.yaml"

    dump_config(cfg, config_path)

    assert load_config(config_path) == cfg


def test_cli_yaml_equivalence_generate(tmp_path):
    from judgearena.config import build_run_config, load_config

    expected = build_run_config(
        [
            "--task",
            "alpaca-eval",
            "--model.name",
            "Dummy/a",
            "--model.baseline",
            "Dummy/b",
            "--judge.model",
            "Dummy/j",
        ]
    )
    yaml_path = tmp_path / "g.yaml"
    yaml_path.write_text(
        "task: alpaca-eval\n"
        "model: {name: Dummy/a, baseline: Dummy/b}\n"
        "judge: {model: Dummy/j}\n"
    )
    actual = load_config(yaml_path)
    assert actual == expected


def test_cli_yaml_equivalence_elo(tmp_path):
    from judgearena.config import build_run_config, load_config

    expected = build_run_config(
        [
            "--task",
            "elo-comparia",
            "--model.name",
            "Dummy/m",
            "--judge.model",
            "Dummy/j",
        ]
    )
    yaml_path = tmp_path / "e.yaml"
    yaml_path.write_text(
        "task: elo-comparia\nmodel: {name: Dummy/m}\njudge: {model: Dummy/j}\n"
    )
    actual = load_config(yaml_path)
    assert actual == expected


def test_config_path_dispatches_elo(tmp_path, monkeypatch):
    captured = {}
    monkeypatch.setattr(cli_module, "configure_logging", lambda *a, **k: None)
    monkeypatch.setattr(
        cli_module,
        "run_benchmark",
        lambda a: captured.setdefault("benchmark", a),
    )
    yaml_path = tmp_path / "e.yaml"
    yaml_path.write_text(
        "task: elo-comparia\nmodel: {name: Dummy/m}\njudge: {model: Dummy/j}\n"
    )
    cli_module.cli(["--config_path", str(yaml_path)])
    assert isinstance(captured["benchmark"], RunConfig)
    assert "elo" not in captured["benchmark"].model_dump()
    assert (
        captured["benchmark"].resolved_task.spec.protocol.baseline.strategy
        == "recorded_opponents"
    )


def test_build_run_config_cli_only():
    from judgearena.config import build_run_config

    cfg = build_run_config(
        [
            "--task",
            "alpaca-eval",
            "--model.name",
            "Dummy/a",
            "--model.baseline",
            "Dummy/b",
            "--judge.model",
            "Dummy/j",
        ]
    )
    assert cfg.task == "alpaca-eval"
    assert cfg.model.name == "Dummy/a"
    assert cfg.model.baseline == "Dummy/b"
    assert cfg.judge.model == "Dummy/j"


def test_build_run_config_cli_overrides_yaml_partial(tmp_path):
    from judgearena.config import build_run_config

    yaml_path = tmp_path / "run.yaml"
    yaml_path.write_text(
        "task: alpaca-eval\n"
        "model: {name: Dummy/a, baseline: Dummy/b}\n"
        "judge: {model: yaml-judge, swap_mode: both}\n"
    )
    cfg = build_run_config(
        ["--config_path", str(yaml_path), "--judge.model", "cli-judge"]
    )
    assert cfg.judge.model == "cli-judge"  # CLI overrides YAML
    assert cfg.judge.swap_mode == "both"  # preserved (partial update)
    assert cfg.model.name == "Dummy/a"  # from YAML
    assert cfg.generation.truncate_all_input_chars == 8192  # model default


def test_build_run_config_engine_kwargs_json():
    from judgearena.config import build_run_config

    cfg = build_run_config(
        [
            "--task",
            "alpaca-eval",
            "--model.name",
            "Dummy/a",
            "--model.baseline",
            "Dummy/b",
            "--judge.model",
            "Dummy/j",
            "--judge.engine_kwargs",
            '{"tensor_parallel_size": 4}',
        ]
    )
    assert cfg.judge.engine_kwargs == {"tensor_parallel_size": 4}


def test_build_run_config_elo_defaults():
    from judgearena.config import build_run_config

    cfg = build_run_config(
        [
            "--task",
            "elo-comparia",
            "--model.name",
            "Dummy/m",
            "--judge.model",
            "Dummy/j",
        ]
    )
    assert "elo" not in cfg.model_dump()
    assert cfg.resolved_task.spec.protocol.runner == "pairwise"
    assert cfg.resolved_task.spec.protocol.scoring.metrics[1].parameters["soft"] is True


@pytest.mark.parametrize(
    "update, message",
    [
        ({"model": {"name": "Dummy/m"}}, "model.name"),
        ({"judge": {"model": "Dummy/j", "swap_mode": "random"}}, "random"),
        ({"run": {"sampling": {"limit": 2}}}, "limit"),
    ],
)
def test_meta_eval_config_rejects_invalid_runtime_settings(update, message):
    with pytest.raises(ValidationError, match=message):
        RunConfig(
            **({"task": "meta-eval-comparia", "judge": {"model": "Dummy/j"}} | update)
        )


def test_meta_eval_quota_follows_task_unless_overridden():
    comparia = get_packaged_task("meta-eval-comparia")
    quota = comparia.spec.sampling.model_copy(
        update={"top_models": 6, "battles_per_model": 15}
    )
    custom = replace(
        comparia, spec=comparia.spec.model_copy(update={"sampling": quota})
    )
    cfg = RunConfig(task=custom.task, resolved_task=custom, judge={"model": "Dummy/j"})
    assert cfg.run.sampling.battles_per_model == 15
    assert cfg.for_task(comparia).run.sampling.battles_per_model == 50
    assert cfg.run.sampling.top_models == 6
    cfg.run.sampling.battles_per_model = 10
    cfg.run.sampling.top_models = 4
    rebound = cfg.for_task(comparia)
    assert rebound.run.sampling.battles_per_model == 10
    assert rebound.run.sampling.top_models == 4


def test_meta_eval_sampling_cli_overrides_partial_yaml(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text(
        "task: meta-eval-comparia\nrun:\n  sampling: {top_models: 4}\n  filters: {lang: [en]}\n"
    )
    args = ["--config", str(path), "--judge.model", "Dummy/j"]
    cfg = build_run_config(
        [
            *args,
            "--run.sampling.method",
            "model_quota",
            "--run.sampling.battles_per_model",
            "12",
        ]
    )
    assert cfg.run.filters == {"lang": ["en"]}
    assert (cfg.run.sampling.top_models, cfg.run.sampling.battles_per_model) == (4, 12)
    cfg = build_run_config(
        [*args, "--run.sampling.method", "random", "--run.sampling.limit", "3"]
    )
    assert cfg.run.sampling == config_module.SamplingArgs(method="random", limit=3)


def test_model_quota_requires_reference_comparisons():
    data = _base_generate()
    data["run"] = {"sampling": {"method": "model_quota"}}
    with pytest.raises(ValidationError, match="model_quota requires"):
        RunConfig(**data)


@pytest.mark.parametrize("name", ["custom-evaluation", "alpaca-eval"])
def test_saved_configuration_keeps_supplied_task_definition(
    tmp_path, monkeypatch, name, caplog
):
    task = get_packaged_task("alpaca-eval")
    spec = task.spec.model_dump()
    spec.update(
        task=name, dataset={"adapter": "custom", "options": {"path": "answers.jsonl"}}
    )
    task = replace(task, spec=type(task.spec).model_validate(spec))
    cfg = RunConfig(
        task=name,
        resolved_task=task,
        model={"name": "Dummy/a"},
        judge={"model": "Dummy/j"},
    )
    path = tmp_path / "config.yaml"
    dump_config(cfg, path)
    monkeypatch.setattr(
        config_module,
        "get_packaged_task",
        lambda _: pytest.fail("Must reload saved task"),
    )
    assert cfg.resolved_task.provenance.source_sha256 == task.provenance.source_sha256
    assert (
        cfg.resolved_task.provenance.resolved_sha256 != task.provenance.resolved_sha256
    )
    caplog.clear()
    assert load_config(path).resolved_task == cfg.resolved_task
    assert "hash" not in caplog.text
    import yaml

    saved = yaml.safe_load(path.read_text())
    # Older snapshots omit defaults introduced by newer schemas.
    definition = saved["resolved_task"]["spec"]
    definition["protocol"]["judge"].pop("calibration_size")
    saved["resolved_task"]["provenance"]["resolved_sha256"] = (
        config_module._canonical_sha256(definition)
    )
    path.write_text(yaml.safe_dump(saved))
    assert load_config(path).resolved_task == cfg.resolved_task
    assert "hash" not in caplog.text
    saved["resolved_task"]["spec"]["description"] = "Edited saved task."
    path.write_text(yaml.safe_dump(saved))
    reloaded = load_config(path)
    assert (
        reloaded.resolved_task.provenance.resolved_sha256
        != cfg.resolved_task.provenance.resolved_sha256
    )
    assert (
        reloaded.resolved_task.provenance.source_sha256 == task.provenance.source_sha256
    )
    assert "hash" in caplog.text


def test_inline_evaluation_uses_supplied_answers_and_saved_protocol(tmp_path):
    import pandas as pd

    from judgearena.benchmarks.runner import run_benchmark
    from judgearena.datasets.data import CompletionData

    rubric = tmp_path / "rubric.txt"
    rubric.write_text('Rate grammar: {completion}\nReturn {{"score": number}}')
    cfg = RunConfig(
        evaluation_name="grammar",
        protocol={
            "runner": "single_answer",
            "generation": {"mode": "single_turn_chat"},
            "judge": {"default_prompt_preset": "single-score"},
        },
        model={"name": "saved-model"},
        judge={
            "model": 'Dummy/{"score": 8}',
            "prompt": {"user_file": rubric, "parser": "json-score"},
        },
        run={
            "result_folder": str(tmp_path / "results"),
            "store_root": None,
            "no_log_file": True,
        },
    )
    data = CompletionData(
        pd.DataFrame({"instruction": ["Say hello"]}),
        pd.DataFrame(
            {
                "instruction_index": [0],
                "model": ["saved-model"],
                "completion": ["Hello."],
            }
        ),
    )
    with pytest.raises(TypeError, match="Supplied data"):
        run_benchmark(cfg, data=pd.DataFrame())
    result = run_benchmark(cfg, data=data)
    assert result["score"].tolist() == [8]
    saved = load_config(next((tmp_path / "results").rglob("config.yaml")))
    assert saved.task == "grammar"
    assert saved.resolved_task.spec.protocol == cfg.protocol
    assert run_benchmark(saved, data=data)["score"].tolist() == [8]


def test_dataset_revision_override_survives_reload_and_rebinding(tmp_path, caplog):
    task = get_packaged_task("alpaca-eval")
    dataset = task.spec.dataset.model_dump()
    source = next(iter(dataset["sources"]))
    dataset["sources"][source]["revision"] = "1" * 40
    cfg = RunConfig(**_base_generate(), dataset=dataset)
    path = tmp_path / "config.yaml"
    dump_config(cfg, path)
    rebound = load_config(path).for_task(task)
    assert rebound.resolved_task.spec.dataset.sources[source].revision == "1" * 40
    assert (
        rebound.resolved_task.provenance.source_sha256 == task.provenance.source_sha256
    )
    assert (
        rebound.resolved_task.provenance.resolved_sha256
        != task.provenance.resolved_sha256
    )

    assert "hash" not in caplog.text


def test_cli_prompt_path_override_uses_cwd_not_config_directory(tmp_path, monkeypatch):
    import yaml

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    (config_dir / "rubric.txt").write_text("Saved {completion}")
    (tmp_path / "override.txt").write_text("Override {completion}")
    config = _base_generate()
    config["judge"]["prompt"] = {"user_file": "rubric.txt", "parser": "json-score"}
    path = config_dir / "run.yaml"
    path.write_text(yaml.safe_dump(config))
    monkeypatch.chdir(tmp_path)
    assert load_config(path).judge.prompt.user_file == config_dir / "rubric.txt"
    direct = RunConfig(
        **(
            config
            | {"judge": {"model": "Dummy/j", "prompt": {"user_file": "override.txt"}}}
        )
    )
    override = build_run_config(
        ["--config_path", str(path), "--judge.prompt.user_file", "override.txt"]
    )
    assert (
        override.judge.prompt.user_file
        == direct.judge.prompt.user_file
        == Path("override.txt")
    )


def test_partial_task_sections_merge_and_replay(tmp_path):
    task = get_packaged_task("alpaca-eval")
    source = next(iter(task.spec.dataset.sources))
    cfg = RunConfig(
        **_base_generate(),
        protocol={"scoring": {"metrics": [{"metric": "pairwise_win_rate"}]}},
        dataset={"sources": {source: {"revision": "1" * 40}}},
    )
    assert cfg.protocol.judge == task.spec.protocol.judge
    assert cfg.protocol.baseline == task.spec.protocol.baseline
    assert [m.metric for m in cfg.protocol.scoring.metrics] == ["pairwise_win_rate"]
    assert (
        cfg.dataset.sources[source].repo_id == task.spec.dataset.sources[source].repo_id
    )
    assert cfg.dataset.sources[source].revision == "1" * 40
    path = tmp_path / "config.yaml"
    dump_config(cfg, path)
    assert load_config(path).for_task(task).resolved_task.spec == cfg.resolved_task.spec


def test_changed_task_identity_does_not_inherit_old_settings():
    with pytest.raises(ValidationError):
        RunConfig(**_base_generate(), protocol={"runner": "single_answer"})
    cfg = RunConfig(**_base_generate(), dataset={"adapter": "custom"})
    assert cfg.dataset.sources == {}
    assert cfg.dataset.fields is None


def test_empty_dataset_overrides_stay_cleared_after_rebinding(tmp_path):
    task = get_packaged_task("alpaca-eval")
    task = replace(
        task,
        spec=task.spec.model_copy(
            update={
                "dataset": task.spec.dataset.model_copy(
                    update={"options": {"path": "old"}}
                )
            }
        ),
    )
    cfg = RunConfig(
        **_base_generate(), resolved_task=task, dataset={"options": {}, "fields": None}
    )
    path = tmp_path / "config.yaml"
    dump_config(cfg, path)
    rebound = load_config(path).for_task(task)
    assert rebound.dataset.options == {}
    assert rebound.dataset.fields is None


@pytest.mark.parametrize(
    "override, expected",
    [
        ("{}", {}),
        ('{"adapter":"custom"}', {}),
        ('{"adapter":"alpaca_eval"}', {"path": "old"}),
    ],
)
def test_cli_dataset_override_respects_inherited_adapter(tmp_path, override, expected):
    path = tmp_path / "run.yaml"
    path.write_text(
        "task: alpaca-eval\nmodel: {name: Dummy/a}\n"
        "judge: {model: Dummy/j}\ndataset: {options: {path: old}}\n"
    )
    flag = "--dataset.options" if override == "{}" else "--dataset"
    cfg = build_run_config(["--config_path", str(path), flag, override])
    assert cfg.dataset.options == expected


def test_cli_task_override_keeps_explicit_protocol(tmp_path):
    from judgearena.config import resolve_cli_config

    path = tmp_path / "run.yaml"
    path.write_text(
        "task: arena-hard-v0.1\nmodel: {name: Dummy/candidate}\njudge: {model: Dummy/judge}\nprotocol: {judge: {default_max_out_tokens: 17}}\n"
    )
    cfg = RunConfig(**resolve_cli_config(["--task", "mt-bench"], config_path=path))
    protocol = cfg.resolved_task.spec.protocol
    assert protocol.generation.mode == "multi_turn_chat"
    assert protocol.baseline.reference_id == "gpt-3.5-turbo"
    assert protocol.judge.default_max_out_tokens == 17
