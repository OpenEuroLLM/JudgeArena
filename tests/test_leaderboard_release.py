import json
import shutil
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from functools import partial
from pathlib import Path

import pandas as pd
import pytest
import yaml

from judgearena.artifacts.prepared import configured_metrics
from judgearena.benchmarks.elo.references import reference_rating_table
from judgearena.benchmarks.runner import run_benchmark
from judgearena.cli import cli
from judgearena.config import ModelArgs, RunConfig
from judgearena.datasets.data import PreferenceData
from judgearena.leaderboard.evaluate import evaluate_release
from judgearena.leaderboard.release import (
    create_release,
    load_release,
    prepare_release,
)
from judgearena.leaderboard.settings import LeaderboardSettings
from judgearena.leaderboard.submissions import add_submission, submission_table
from judgearena.models import PreparedModel
from judgearena.tasks.registry import load_tasks


def no_inference(*args, **kwargs):
    pytest.fail("cache replay attempted inference")


def metrics(output):
    return json.loads((output / "evaluation.json").read_text())["metrics"]


def fresh_replay(release, output, cache):
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from judgearena.config import ModelArgs
from judgearena.models import PreparedModel
from judgearena.leaderboard.evaluate import evaluate_release

def no_inference(*args, **kwargs):
    raise AssertionError('fresh-process cache miss')
PreparedModel.materialize = no_inference
evaluate_release(sys.argv[1], ModelArgs(name='Dummy/candidate', temperature=0.7), sys.argv[2],
                 store_root=sys.argv[3])
""",
            str(release),
            str(output),
            str(cache),
        ],
        check=True,
    )


@pytest.fixture
def arena(tmp_path):
    battles = pd.DataFrame(
        dict(
            battle_id=[f"b{i}" for i in range(6)],
            instruction=[f"Q{i}" for i in range(6)],
            model_a="a",
            model_b="b",
            completion_a="First",
            completion_b="Second",
            reference_pref=[0, 1, 0.5] * 2,
            lang=["en"] * 3 + ["de"] * 3,
            split_group=range(6),
        )
    )
    panel = battles.assign(opponent_slot=["a", "b"] * 3, opponent_model=["a", "b"] * 3)
    cfg = RunConfig(
        task="arena-hard-v0.1",
        model={"name": "a"},
        judge={"model": "Dummy/score A: 6 score B: 8", "swap_mode": "both"},
        protocol={
            "baseline": {"strategy": "none"},
            "judge": {"prompt": {"preset": "default"}, "preference_temperature": 2},
            "scoring": {
                "metrics": [
                    dict(
                        metric="bradley_terry",
                        name=name,
                        parameters=dict(
                            soft=soft,
                            fit_mode="frozen",
                            baseline_model="a",
                            n_bootstraps=0,
                        ),
                    )
                    for name, soft in (("elo", False), ("soft_elo", True))
                ]
                + [dict(metric="pairwise_win_rate")],
            },
        },
        run={"store_root": str(tmp_path / "cache"), "use_tqdm": False},
    )
    return cfg, battles, panel


def test_reference_rating_validation(arena, tmp_path, monkeypatch):
    cfg, battles, panel = arena
    output = tmp_path / "generation-only"
    with pytest.raises(ValueError, match="leaderboard evaluate --stage generate"):
        create_release(
            cfg.model_copy(update={"stage": "generate"}),
            battles,
            panel,
            output,
            version="v1",
        )
    assert not output.exists()
    values = cfg.model_dump(exclude={"resolved_task"})
    values["protocol"]["judge"].update(
        calibrate_temperature=True, calibration_min_battles=0
    )
    with monkeypatch.context() as guard:
        guard.setattr(PreparedModel, "materialize", no_inference)
        for request in values["protocol"]["scoring"]["metrics"][:2]:
            request["breakdown_by"] = ["lang"]
        rare = battles.copy()
        rare.loc[rare.lang == "de", "model_a"] = "rare"
        with pytest.raises(ValueError, match="reference support .*lang=de.*'a'"):
            create_release(
                RunConfig(**values),
                rare,
                panel,
                tmp_path / "unsupported",
                version="v1",
                labels="judge",
            )
        for request in values["protocol"]["scoring"]["metrics"][:2]:
            request["breakdown_by"] = []
    calibration_cfg = RunConfig(**values)
    calibration = pd.concat([battles, battles], ignore_index=True).assign(
        battle_id=[f"c{i}" for i in range(12)], reference_pref=[0] * 3 + [1] * 9
    )
    release = tmp_path / "calibrated"
    create_release(
        calibration_cfg, calibration, panel, release, version="v1", labels="judge"
    )
    saved = yaml.safe_load((release / "execution/config.yaml").read_text())
    # The dummy judge's B score is two points higher; B won 9 of 12 reference battles.
    assert saved["protocol"]["judge"]["preference_temperature"] == pytest.approx(
        0.549306, abs=1e-5
    )
    assert saved["protocol"]["judge"]["calibrate_temperature"] is False
    assert calibration_cfg.preference_settings.calibrate_temperature is True
    with monkeypatch.context() as guard:
        guard.setattr(
            "judgearena.benchmarks.pairwise.calibration.calibrated_temperature",
            lambda *a, **kw: pytest.fail("Submission recalibrated the frozen judge"),
        )
        candidate = ModelArgs(name="Dummy/new-model")
        first = evaluate_release(release, candidate, tmp_path / "first")
        guard.setattr(PreparedModel, "materialize", no_inference)
        replay = evaluate_release(release, candidate, tmp_path / "replay")
        pd.testing.assert_frame_equal(first, replay)
    # A sampled panel must reuse both the ordinary answer order and calibration sample.
    from judgearena.leaderboard.release import prepare_release
    from judgearena.leaderboard.settings import LeaderboardSettings

    values["protocol"]["baseline"] = {"strategy": "recorded_opponents"}
    values["protocol"]["judge"]["calibration_size"] = 10
    values["model"] = {"name": "Dummy/new-model"}
    values["judge"]["swap_mode"] = "fixed"
    direct_cfg = RunConfig(**values)
    data = PreferenceData.from_battles(calibration.assign(instruction_index=range(12)))
    direct, board, submitted = (
        tmp_path / name for name in ("direct", "board", "submitted")
    )
    run_benchmark(direct_cfg, data=data, output_dir=direct)
    with monkeypatch.context() as guard:
        guard.setattr(PreparedModel, "materialize", no_inference)
        prepare_release(direct_cfg, LeaderboardSettings(version="v1"), board, data=data)
        evaluate_release(board, direct_cfg.model, submitted)
    pd.testing.assert_frame_equal(
        pd.read_parquet(direct / "outcomes.parquet"),
        pd.read_parquet(submitted / "outcomes.parquet"),
    )

    battles = battles.copy()
    battles.loc[0, "reference_pref"] = None
    with pytest.raises(ValueError, match="reference_pref"):
        create_release(cfg, battles, panel, tmp_path / "invalid-label", version="v1")
    battles.loc[0, "reference_pref"] = 0.25
    cfg.judge.model = "Dummy/unparseable"
    release = tmp_path / "human"
    create_release(cfg, battles, panel, release, version="v1", labels="human")
    with pytest.raises(ValueError, match="Cannot submit elo"):
        evaluate_release(
            release, ModelArgs(name="Dummy/candidate"), tmp_path / "invalid"
        )
    assert not (tmp_path / "invalid/release.json").exists()
    configured, _ = configured_metrics(cfg)
    # Use the same reference labels in an ordinary frozen run and the saved release.
    _, saved = load_release(release)
    candidate = panel.head(1).assign(
        model_a="new", model_b="b", pref=0.5, pref_hard=0.5, evaluation_model="new"
    )
    ratings = saved.pivot(index="model", columns="method", values="rating")
    for name, metric in configured:
        ordinary = replace(metric, fit_mode="frozen").calculate(
            candidate, reference_battles=battles
        )
        assert ordinary["reference_ratings"] == ratings[name].to_dict()
    assert ratings.loc["b", "elo"] != ratings.loc["b", "soft_elo"]
    outcomes = battles.assign(pref=battles.reference_pref)
    outcomes.loc[0, "pref"] = float("nan")
    assert (
        len(reference_rating_table(outcomes, configured, seed=42, group_by="lang")) == 8
    )
    for mask, error in (
        (outcomes.lang == "de", "de.*valid"),
        (outcomes.pref <= 0.5, "connected"),
    ):
        with pytest.raises(ValueError, match=error):
            reference_rating_table(
                outcomes.assign(pref=outcomes.pref.mask(mask)),
                configured,
                seed=42,
                group_by="lang",
            )


@pytest.mark.parametrize("group_by", [None, "category"])
def test_frozen_graph_replay_and_collection(tmp_path, arena, monkeypatch, group_by):
    cfg, battles, panel = arena
    release, output, collection = [
        tmp_path / p for p in ("release", "first", "entries")
    ]
    for frame in (battles, panel):
        frame["session_id"] = "shared-session"
        frame.pop("split_group")
        langs = frame.pop("lang")
        if group_by:
            frame[group_by] = langs.map({"en": "01", "de": "02"})
    if group_by:
        values = cfg.model_dump(exclude={"resolved_task"})
        values["protocol"]["scoring"]["metrics"][1]["breakdown_by"] = ["category"]
        cfg = RunConfig(**values)
    cfg.run.seed = 73
    for request in cfg.resolved_task.spec.protocol.scoring.metrics:
        if request.name in ("elo", "soft_elo"):
            request.parameters["n_bootstraps"] = 1 if request.name == "elo" else 2
        if request.name == "soft_elo":
            request.parameters["bootstrap_group"] = "session_id"
    create_release(cfg, battles, panel, release, version="v1", labels="judge")
    manifest, ratings = load_release(release)
    assert {m["name"]: m["bootstrap_group"] for m in manifest["rating_metrics"]} == {
        "elo": "question_id",
        "soft_elo": "session_id",
    }
    soft = ratings.loc[ratings.method == "soft_elo"]
    assert soft.ci_low.eq(soft.ci_high).all()

    frozen = (release / "ratings.parquet").read_bytes()
    candidate = ModelArgs(name="Dummy/candidate", temperature=0.7)
    evaluate = partial(evaluate_release, release, candidate)
    generated = evaluate(tmp_path / "generated", stage="generate")
    with pytest.raises(FileNotFoundError):
        add_submission(release, generated.parent, collection)
    answers = generated.parent / "answers.parquet"
    loose = tmp_path / "answers.parquet"
    loose.write_bytes(answers.read_bytes())
    with pytest.raises(ValueError, match="generation.json"):
        evaluate(output, answers=loose)
    first = evaluate(output, answers=answers)
    soft = first.loc[first.method == "soft_elo"]
    assert soft.ci_low.eq(soft.ci_high).all()
    receipt = json.loads((output / "release.json").read_text())
    assert receipt["bootstrap_seed"] == 73
    assert receipt["n_bootstraps"] == {"elo": 1, "soft_elo": 2}
    saved = yaml.safe_load((output / "config.yaml").read_text())
    assert saved["model"]["temperature"] == 0.7 and saved["run"]["seed"] == 73
    for name, count in receipt["n_bootstraps"].items():
        assert first.loc[first.method == name, "n_bootstraps"].eq(count).all()
    outcomes = pd.read_parquet(output / "outcomes.parquet")
    assert outcomes.groupby("model_b").completion_b.first().to_dict() == {
        "a": "First",
        "b": "Second",
    }

    def interrupt_write(entry, stream, **kwargs):
        stream.write("{")
        raise InterruptedError

    with monkeypatch.context() as patch:
        patch.setattr(json, "dump", interrupt_write)
        with pytest.raises(InterruptedError):
            add_submission(release, output, collection)
    assert not list(collection.glob("*.json"))
    entry = add_submission(release, output, collection)
    table = submission_table(
        release, collection, breakdown=group_by, overall=group_by is None
    )
    if group_by:
        assert set(table.entry_type) == {"reference", "submission"}
        assert set(table.method) == {"soft_elo"}
        assert set(table[group_by]) == {"01", "02"}
    else:
        assert set(table.entry_type) == {
            "reference",
            "submission",
            "historical_reference",
        }
        assert "lang" not in table
    assert set(first.method) == {"elo", "soft_elo", "pairwise_win_rate"}

    other = tmp_path / "other"
    evaluate_release(release, ModelArgs(name="Dummy/other"), other)
    add_submission(release, other, collection)
    compare_columns = ["instruction_index", "model_b", "completion_b"]
    pd.testing.assert_frame_equal(
        pd.read_parquet(other / "outcomes.parquet")[compare_columns],
        outcomes[compare_columns],
    )
    overall = submission_table(release, collection, overall=True)
    assert set(overall.loc[overall.entry_type == "submission", "model"]) == {
        candidate.name,
        "Dummy/other",
    }
    assert set(overall.loc[overall.entry_type == "reference", "method"]) == {
        "elo",
        "soft_elo",
    }

    cache = tmp_path / "relocated-cache"
    shutil.move(tmp_path / "cache", cache)
    replay = tmp_path / "fresh"
    fresh_replay(release, replay, cache)
    assert metrics(replay) == metrics(output)
    assert add_submission(release, replay, collection) == entry
    assert (release / "ratings.parquet").read_bytes() == frozen

    # Even an empty collection must reject a receipt with different interval settings.
    receipt = replay / "release.json"
    receipt.write_text(
        json.dumps({**json.loads(receipt.read_text()), "n_bootstraps": 11})
    )
    with pytest.raises(ValueError, match="Bootstrap settings differ"):
        add_submission(release, replay, tmp_path / "empty-collection")
    receipt.write_text(json.dumps({"version": "other", "files": {}}))
    with pytest.raises(ValueError, match="different release"):
        add_submission(release, replay, collection)
    (output / "results.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        add_submission(release, output, collection)
    (release / "ratings.parquet").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_release(release)


def test_disconnected_winrate_release(tmp_path, arena):
    cfg, battles, panel = arena
    candidate = ModelArgs(name="Dummy/candidate")
    battles = battles.drop(columns="lang")
    panel = panel.drop(columns="lang")
    # Win-rate metrics do not require a connected rating graph.
    values = cfg.model_dump(exclude={"resolved_task"})
    values["protocol"]["scoring"]["metrics"] = [{"metric": "pairwise_win_rate"}]
    disconnected = pd.concat(
        [
            battles,
            battles.assign(
                battle_id=battles.battle_id + "-other", model_a="c", model_b="d"
            ),
        ]
    )
    panel.loc[panel.opponent_slot == "a", ["opponent_model", "model_a"]] = "panel-only"
    winrate = tmp_path / "winrate"
    create_release(RunConfig(**values), disconnected, panel, winrate, version="wr")
    with pytest.raises(ValueError, match="new model"):
        evaluate_release(winrate, ModelArgs(name="panel-only"), tmp_path / "self")
    assert evaluate_release(
        winrate, candidate, tmp_path / "wr-run"
    ).method.tolist() == ["pairwise_win_rate"]

    observed = json.loads((winrate / "results.json").read_text())[
        "observed_reference_metrics"
    ]
    assert observed["a"]["pairwise_win_rate"]["winrate"] == 0.5
    table = submission_table(winrate, tmp_path / "empty", overall=True)
    assert table.set_index("model").at["a", "winrate"] == 0.5


def test_baseline_cli_replay(tmp_path, monkeypatch):
    data = PreferenceData.from_battles(
        pd.DataFrame(
            {
                "instruction_index": [10, 20],
                "instruction": ["Q1", "Q2"],
                "lang": ["en", "de"],
                "model_a": "b",
                "model_b": "c",
                "completion_a": "Answer",
                "completion_b": "Answer",
            }
        )
    )
    monkeypatch.setattr("judgearena.datasets.load_task_data", lambda task: data)
    config = dict(
        task="elo-lmarena-140k",
        model={"baseline": ["b", "c"]},
        judge=dict(model="Dummy/[[A>B]]", swap_mode="fixed"),
        protocol=dict(
            judge={"prompt": {"preset": "arena-hard"}},
            scoring={
                "metrics": [{"metric": "pairwise_win_rate", "breakdown_by": ["lang"]}]
            },
        ),
        run=dict(
            store_root=str(tmp_path / "cache"),
            sampling={"method": "random", "limit": 2},
            filters={"model_a": ["b"]},
        ),
        leaderboard=dict(version="v1"),
    )
    path = tmp_path / "create.yaml"
    create = ["leaderboard", "create", "--config", str(path)]
    path.write_text(yaml.safe_dump(config))
    release, output = tmp_path / "release", tmp_path / "first"
    with pytest.raises(ValueError, match="leaderboard evaluate --stage generate"):
        cli([*create, "--stage", "generate", "--output", str(release)])
    generation = RunConfig(
        task=config["task"],
        stage="generate",
        model={"name": "Dummy/candidate", "baseline": "b"},
    )
    with pytest.raises(ValueError, match="leaderboard evaluate --stage generate"):
        prepare_release(
            generation, LeaderboardSettings(version="v1"), release, data=data
        )
    cli([*create, "--output", str(release)])
    assignments = pd.read_parquet(release / "baselines.parquet")
    assert assignments.groupby("instruction_index").model.apply(set).to_dict() == {
        10: {"b", "c"},
        20: {"b", "c"},
    }
    with pytest.raises(ValueError, match="model.baseline"):
        cli(
            [
                *create,
                "--candidate",
                str(release),
                "--output",
                str(tmp_path / "invalid"),
            ]
        )
    outputs = pd.concat(
        [
            data.model_outputs.assign(completion="Ignore these supplied baselines"),
            data.instructions.reset_index().assign(
                model="candidate", completion="Answer"
            ),
        ]
    )
    evaluate_release(
        release,
        ModelArgs(name="candidate", temperature=0),
        output,
        model_outputs=outputs,
    )
    frozen_ids = pd.read_parquet(release / "instructions.parquet").index.tolist()
    assert (
        pd.read_parquet(output / "answers.parquet").instruction_index.tolist()
        == frozen_ids
    )
    scores = metrics(output)["pairwise_win_rate"]
    assert scores["winrate"] == 1 and scores["num_wins"] == 4
    assert len(scores["groups"]["lang"]) == 2
    monkeypatch.setattr(PreparedModel, "materialize", no_inference)
    direct = tmp_path / "direct"
    run_config = {key: value for key, value in config.items() if key != "leaderboard"}
    cfg = RunConfig(**{**run_config, "model": {**config["model"], "name": "candidate"}})
    candidate = outputs.loc[outputs.model == "candidate"]
    run_benchmark(
        cfg,
        data=replace(data, model_outputs=pd.concat([data.model_outputs, candidate])),
        output_dir=direct,
    )
    pd.testing.assert_frame_equal(
        pd.read_parquet(direct / "outcomes.parquet"),
        pd.read_parquet(output / "outcomes.parquet"),
    )
    assert metrics(direct) == metrics(output)
    submission = tmp_path / "model.yaml"
    submission.write_text("model: {name: overridden, temperature: 0}\n")
    replay = tmp_path / "replay"
    command = [
        "leaderboard",
        "evaluate",
        "--leaderboard",
        str(release),
        "--config",
        str(submission),
        "--model.name",
        "candidate",
        "--answers",
        str(output / "answers.parquet"),
        "--output",
        str(replay),
    ]
    cli(command + ["--model.temperature", "0.8"])
    assert metrics(replay) == metrics(output)
    for flag, error in (
        ("--model.baseline", "Extra inputs are not permitted"),
        ("--judge.model", "model, stage settings only"),
    ):
        with pytest.raises(ValueError, match=error):
            cli(command + [flag, "changed"])
    for flag in ("--seed", "--n-bootstraps"):
        with pytest.raises(SystemExit):
            cli(command + [flag, "7"])


def test_custom_criteria_task_and_portable_replay(tmp_path, capsys):
    config = yaml.safe_load(
        Path("configs/leaderboard/arena-hard-quality-v1.yaml").read_text()
    )
    rubric = tmp_path / "rubric.yaml"
    shutil.copyfile("configs/leaderboard/quality-rubric.yaml", rubric)
    config["judge"]["model"] = 'Dummy/{"criteria": {"clarity": 8, "completeness": 6}}'
    config["run"]["store_root"] = str(tmp_path / "cache")
    components = tmp_path / "tasks/custom/components.py"
    components.parent.mkdir(parents=True)
    components.write_text("""import pandas as pd
from judgearena.datasets.registry import DatasetAdapter
from judgearena.datasets.data import CompletionData
class Adapter(DatasetAdapter):
    def load_data(self):
        return CompletionData(pd.DataFrame({'instruction':['Q1','Q2'], 'lang':['en','de']}))
class Metric:
    def calculate(self, rows):
        return {'custom': {'count': len(rows)}}
    def render(self, values):
        return str(values)
""")
    config["protocol"]["judge"]["prompt"]["options"]["criteria_file"] = str(rubric)
    cfg = RunConfig(
        model={"name": "Dummy/candidate"},
        **{k: v for k, v in config.items() if k != "leaderboard"},
    )
    task = cfg.resolved_task.spec.model_dump(mode="json")
    task.update(task="custom-quality", dataset={"adapter": "./components.py:Adapter"})
    task["protocol"]["scoring"]["metrics"].append(
        dict(metric="./components.py:Metric", name="custom", breakdown_by=["lang"])
    )
    (components.parent / "custom.yaml").write_text(yaml.safe_dump(task))
    cfg = RunConfig(
        resolved_task=load_tasks(components.parent.parent)["custom-quality"],
        model=cfg.model,
        judge=cfg.judge,
        run=cfg.run,
    )
    config = {**cfg.model_dump(mode="json"), "leaderboard": {"version": "custom"}}
    path, release = tmp_path / "config.yaml", tmp_path / "release"
    path.write_text(yaml.safe_dump(config))
    create_command = ["leaderboard", "create", "--config", str(path)]
    cli([*create_command, "--output", str(release)])
    with pytest.raises(ValueError, match="generation-only"):
        cli(
            [
                *create_command,
                "--stage",
                "generate",
                "--output",
                str(tmp_path / "invalid-stage"),
            ]
        )
    rubric.unlink()
    shutil.rmtree(components.parent)
    for name in ("candidate", "second"):
        output = tmp_path / name
        evaluate_release(
            release, ModelArgs(name=f"Dummy/{name}", temperature=0.7), output
        )
    add = partial(add_submission, release, collection=tmp_path / "entries")
    with ThreadPoolExecutor(max_workers=3) as pool:
        entries = list(
            pool.map(
                add, [tmp_path / name for name in ("candidate", "second", "candidate")]
            )
        )
    assert entries[0] == entries[2] != entries[1]
    table = submission_table(release, tmp_path / "entries")
    assert set(table["score"].dropna()) == {7}
    assert set(table["criteria.clarity.score"].dropna()) == {8}
    assert set(table["criteria.completeness.score"].dropna()) == {6}
    overall = submission_table(release, tmp_path / "entries", overall=True)
    assert overall["custom.count"].dropna().tolist() == [2, 2]
    with pytest.raises(ValueError, match="Unknown breakdown"):
        submission_table(release, tmp_path / "entries", breakdown="missing")
    capsys.readouterr()
    cli(
        [
            "leaderboard",
            "table",
            "--leaderboard",
            str(release),
            "--collection",
            str(tmp_path / "entries"),
            "--breakdown",
            "lang",
            "--columns",
            "model",
            "custom.count",
        ]
    )
    displayed = capsys.readouterr().out
    rows = [line.split() for line in displayed.splitlines()]
    assert rows[0] == ["lang", "model", "custom.count"]
    assert sorted(rows[1:]) == sorted(
        [lang, f"Dummy/{model}", "1"]
        for lang in ("en", "de")
        for model in ("candidate", "second")
    )

    entry_path = next((tmp_path / "entries").glob("*.json"))
    entry = json.loads(entry_path.read_text())
    entry["result"]["metrics"]["custom"]["groups"]["category"] = []
    entry_path.write_text(json.dumps(entry))
    empty = submission_table(
        release,
        tmp_path / "entries",
        breakdown="category",
        columns=["model", "custom.count"],
    )
    assert empty.empty and list(empty.columns) == ["category", "model", "custom.count"]

    fresh_replay(release, tmp_path / "fresh", tmp_path / "cache")
    assert metrics(tmp_path / "candidate") == metrics(tmp_path / "fresh")


def test_sampled_opponent_panel_replays_ordinary_run(arena, tmp_path, monkeypatch):
    from judgearena import datasets
    from judgearena.leaderboard.release import prepare_release
    from judgearena.leaderboard.settings import LeaderboardSettings

    cfg, battles, _ = arena
    battles["instruction_index"] = [10, 10, 20, 30, 40, 50]
    battles.loc[1, "instruction"] = battles.loc[0, "instruction"]
    battles.loc[0, "reference_pref"] = float("nan")
    battles.loc[2, "model_a"] = "rare"
    battles.loc[5, ["completion_a", "completion_b"]] = "  "
    battles["session"] = "same-session"
    data = PreferenceData.from_battles(battles.drop(columns="split_group"))
    values = cfg.model_dump(exclude={"resolved_task"})
    values["protocol"]["baseline"] = {"strategy": "recorded_opponents"}
    values["protocol"]["scoring"]["metrics"] = [
        {"metric": "pairwise_win_rate"},
        {
            "metric": "bradley_terry",
            "parameters": {
                "baseline_model": "a",
                "fit_mode": "frozen",
                "bootstrap_group": "split_group",
                "n_bootstraps": 3,
            },
        },
    ]
    values["model"] = {"name": "Dummy/candidate"}
    cfg = RunConfig(**values)
    direct, release, replay = [
        tmp_path / name for name in ("direct", "board", "replay")
    ]
    run_benchmark(cfg, data=data, output_dir=direct)
    monkeypatch.setattr(datasets, "load_task_data", lambda *_: data)
    monkeypatch.setattr(PreparedModel, "materialize", no_inference)
    prepare_release(cfg, LeaderboardSettings(version="v1"), release)
    assert "b5" not in pd.read_parquet(release / "panel.parquet").battle_id.tolist()
    evaluate_release(release, cfg.model, replay)
    pd.testing.assert_frame_equal(
        pd.read_parquet(direct / "outcomes.parquet"),
        pd.read_parquet(replay / "outcomes.parquet"),
    )
    ordinary, submitted = metrics(direct), metrics(replay)
    assert submitted["pairwise_win_rate"] == ordinary["pairwise_win_rate"]
    assert "rating" in submitted["bradley_terry"]
    for key, value in submitted["bradley_terry"].items():
        assert ordinary["bradley_terry"][key] == value

    values["protocol"]["scoring"]["metrics"] = [{"metric": "pairwise_win_rate"}]
    cfg = RunConfig(**values)
    data = PreferenceData.from_battles(battles.drop(columns="reference_pref"))
    with pytest.raises(ValueError, match="No usable human reference"):
        prepare_release(
            cfg,
            LeaderboardSettings(version="v2", labels="human"),
            tmp_path / "invalid",
            data=data,
        )
    unlabeled = tmp_path / "panel-only"
    prepare_release(cfg, LeaderboardSettings(version="v2"), unlabeled, data=data)
    assert "outcomes.parquet" not in load_release(unlabeled)[0]["files"]
    evaluate_release(unlabeled, cfg.model, tmp_path / "winrate")
    assert (
        metrics(tmp_path / "winrate")["pairwise_win_rate"]
        == ordinary["pairwise_win_rate"]
    )


@pytest.mark.parametrize(
    "baseline,has_references", [(None, True), ("b", True), ("b", False)]
)
def test_joint_and_frozen_metrics_use_task_references(
    arena, tmp_path, monkeypatch, baseline, has_references
):
    from judgearena.datasets.data import CompletionData
    from judgearena.leaderboard.release import prepare_release
    from judgearena.leaderboard.settings import LeaderboardSettings

    cfg, battles, _ = arena
    data = PreferenceData.from_battles(battles)
    if not has_references:
        data = CompletionData(data.instructions, data.model_outputs)
    values = cfg.model_dump(exclude={"resolved_task"})
    values["model"] = dict(name="Dummy/candidate", baseline=baseline)
    values["protocol"]["baseline"] = {"strategy": "recorded_opponents"}
    values["protocol"]["scoring"]["metrics"] = [
        dict(metric="bradley_terry", name=mode, parameters={"fit_mode": mode})
        for mode in (("joint", "frozen") if has_references else ("joint",))
    ]
    cfg = RunConfig(**values)
    release, direct, replay = [
        tmp_path / name for name in ("release", "direct", "replay")
    ]
    run_benchmark(cfg, data=data, output_dir=direct)
    if baseline and has_references:
        judged = tmp_path / "judged"
        manifest = prepare_release(
            cfg,
            LeaderboardSettings(version="judged", labels="judge"),
            judged,
            data=data,
        )
        assert (
            manifest["labels"] == "judge" and "annotations.parquet" in manifest["files"]
        )
        saved = pd.read_parquet(judged / "scoring_references.parquet")
        outcomes = pd.read_parquet(judged / "outcomes.parquet")
        assert saved.reference_pref.tolist() == outcomes.pref.tolist()
        assert set(saved.reference_pref).isdisjoint(battles.reference_pref)
    monkeypatch.setattr(PreparedModel, "materialize", no_inference)
    manifest = prepare_release(
        cfg, LeaderboardSettings(version="v1"), release, data=data
    )
    assert [metric["name"] for metric in manifest["rating_metrics"]] == (
        ["frozen"] if has_references else []
    )
    evaluate_release(release, ModelArgs(name=cfg.model.name), replay)
    assert metrics(replay)["joint"] == metrics(direct)["joint"]
    if has_references:
        assert (
            metrics(replay)["frozen"]["rating"] == metrics(direct)["frozen"]["rating"]
        )
