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

from judgearena.benchmarks.runner import run_benchmark
from judgearena.cli import cli
from judgearena.config import ModelArgs, RunConfig
from judgearena.datasets.data import PreferenceData
from judgearena.leaderboard.evaluate import evaluate_release
from judgearena.leaderboard.release import (
    create_release,
    load_manifest,
    prepare_release,
    release_inputs,
)
from judgearena.leaderboard.settings import LeaderboardSettings
from judgearena.leaderboard.submissions import add_submission, submission_table
from judgearena.models import PreparedModel
from judgearena.tasks.registry import load_tasks


def no_inference(*args, **kwargs):
    pytest.fail("cache replay attempted inference")


def metrics(output):
    return json.loads((output / "results.json").read_text())["metrics"]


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
        annotate_references=True, calibrate_temperature=True, calibration_min_battles=0
    )
    for request in values["protocol"]["scoring"]["metrics"][:2]:
        request["parameters"]["reference_pref_col"] = "pref"
    calibration_cfg = RunConfig(**values)
    calibration = pd.concat([battles, battles], ignore_index=True).assign(
        battle_id=[f"c{i}" for i in range(12)], reference_pref=[0] * 3 + [1] * 9
    )
    release = tmp_path / "calibrated"
    create_release(calibration_cfg, calibration, panel, release, version="v1")
    saved = yaml.safe_load((release / "execution/config.yaml").read_text())
    # The dummy judge's B score is two points higher; B won 9 of 12 reference battles.
    assert saved["protocol"]["judge"]["preference_temperature"] == pytest.approx(
        0.549306, abs=1e-5
    )
    assert saved["protocol"]["judge"]["calibrate_temperature"] is False
    assert calibration_cfg.preference_settings.calibrate_temperature is True
    # Replay the ordinary run to check the sampled panel and calibration order together.
    values["protocol"]["baseline"] = {"strategy": "recorded_opponents"}
    values["protocol"]["judge"]["calibration_size"] = 10
    values["model"] = {"name": "Dummy/new-model"}
    values["judge"]["swap_mode"] = "fixed"
    for request in values["protocol"]["scoring"]["metrics"][:2]:
        request["parameters"]["reference_pref_col"] = "reference_pref"
    direct_cfg = RunConfig(**values)
    data = PreferenceData.from_battles(calibration.assign(instruction_index=range(12)))
    direct, board, submitted = (
        tmp_path / name for name in ("direct", "board", "submitted")
    )
    run_benchmark(direct_cfg, data=data, output_dir=direct)
    with monkeypatch.context() as guard:
        guard.setattr(PreparedModel, "materialize", no_inference)
        prepare_release(direct_cfg, LeaderboardSettings(version="v1"), board, data=data)
        guard.setattr(
            "judgearena.benchmarks.pairwise.calibration.calibrated_temperature",
            lambda *a, **kw: pytest.fail("Submission recalibrated the judge"),
        )
        evaluate_release(board, direct_cfg.model, submitted)
    pd.testing.assert_frame_equal(
        pd.read_parquet(direct / "outcomes.parquet"),
        pd.read_parquet(submitted / "outcomes.parquet"),
    )


@pytest.mark.parametrize("group_by", [None, "method"])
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
    values = cfg.model_dump(exclude={"resolved_task"})
    values["protocol"]["judge"]["annotate_references"] = True
    for request in values["protocol"]["scoring"]["metrics"][:2]:
        request["parameters"]["reference_pref_col"] = "pref"
    if group_by:
        values["protocol"]["scoring"]["metrics"][1]["breakdown_by"] = [group_by]
    cfg = RunConfig(**values)
    cfg.run.seed = 73
    for request in cfg.resolved_task.spec.protocol.scoring.metrics:
        if request.name in ("elo", "soft_elo"):
            request.parameters["n_bootstraps"] = 1 if request.name == "elo" else 2
        if request.name == "soft_elo":
            request.parameters["bootstrap_group"] = "session_id"
    create_release(cfg, battles, panel, release, version="v1")
    manifest = load_manifest(release)
    assert manifest["schema_version"] == 1
    assert "ratings.parquet" not in manifest["files"]
    history = pd.read_parquet(release / "reference_battles.parquet")
    assert history.reference_pref.tolist() == battles.reference_pref.tolist()
    assert history.pref.tolist() == pytest.approx([0.5] * len(battles))
    orientations = pd.read_parquet(release / "outcomes.parquet").orientation
    assert orientations.value_counts().to_dict() == dict(
        direct=len(battles), reversed=len(battles)
    )
    frozen = (release / "reference_battles.parquet").read_bytes()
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
    for name, count in (("elo", 1), ("soft_elo", 2)):
        assert set(first.loc[first.method == name, "n_bootstraps"]) == {count}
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
    assert set(table.entry_type) == {"reference", "submission"}
    if group_by:
        assert set(table.method) == {"soft_elo"}
        assert set(table["group.method"]) == {"01", "02"}
        assert set(table.loc[table.entry_type == "reference", "model"]) == {"a", "b"}
    else:
        assert "lang" not in table

    binding = collection / ".collection-release"
    original = binding.read_bytes()
    binding.unlink()
    with pytest.raises(ValueError, match="no release binding"):
        add_submission(release, output, collection)
    binding.write_bytes(original)
    other = tmp_path / "other"
    evaluate_release(release, ModelArgs(name="Dummy/other"), other)
    with monkeypatch.context() as patch:
        patch.setattr(
            "judgearena.leaderboard.submissions._entries",
            lambda *_: pytest.fail("rescanned collection"),
        )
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
    with monkeypatch.context() as patch:
        entries = [json.loads(path.read_text()) for path in collection.glob("*.json")]
        for item, rating in zip(entries, ["inf", "-inf"], strict=True):
            item["result"]["metrics"]["elo"]["rating"] = rating
        patch.setattr("judgearena.leaderboard.submissions._entries", lambda *_: entries)
        ranked = submission_table(
            release, collection, overall=True, sort_by="rating", ascending=False
        )
        assert ranked.rating.iloc[0] == float("inf")
        assert ranked.rating.dropna().iloc[-1] == float("-inf")
    cache = tmp_path / "relocated-cache"
    shutil.move(tmp_path / "cache", cache)
    replay = tmp_path / "fresh"
    fresh_replay(release, replay, cache)
    assert metrics(replay) == metrics(output)
    assert add_submission(release, replay, collection) == entry
    assert (release / "reference_battles.parquet").read_bytes() == frozen

    receipt = replay / "release.json"
    incomplete = json.loads(receipt.read_text())
    incomplete["submission_files"].pop("config.yaml")
    receipt.write_text(json.dumps(incomplete))
    with pytest.raises(ValueError, match="checksums"):
        add_submission(release, replay, collection)
    receipt.write_text(json.dumps({"version": "other", "files": {}}))
    with pytest.raises(ValueError, match="different release"):
        add_submission(release, replay, collection)
    (output / "results.json").write_text("{}")
    with pytest.raises(ValueError, match="checksum"):
        add_submission(release, output, collection)
    (release / "reference_battles.parquet").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        load_manifest(release)


def test_frozen_breakdown_requires_grouped_reference_battles(tmp_path, arena):
    cfg, battles, panel = arena
    values = cfg.model_dump(exclude={"resolved_task"})
    for request in values["protocol"]["scoring"]["metrics"]:
        request["breakdown_by"] = ["lang"]
    release = tmp_path / "board"
    create_release(
        RunConfig(**values), battles.drop(columns="lang"), panel, release, version="v1"
    )
    out = tmp_path / "candidate"
    evaluate_release(release, ModelArgs(name="Dummy/new"), out)
    result = metrics(out)
    assert "rating" in result["elo"]
    assert "lang" in result["elo"]["breakdown_errors"]
    assert "lang" not in result["elo"]["groups"]
    assert len(result["pairwise_win_rate"]["groups"]["lang"]) == 2

    collection = tmp_path / "entries"
    assert submission_table(release, collection, breakdown="lang").empty
    add_submission(release, out, collection)
    grouped = submission_table(release, collection, breakdown="lang")
    failed = grouped[grouped.method == "elo"]
    assert failed.error.tolist() == [result["elo"]["breakdown_errors"]["lang"]]
    assert set(grouped.loc[grouped.method == "pairwise_win_rate", "lang"]) == {
        "de",
        "en",
    }

    # Only the German reference pool lacks the configured anchor.
    battles.loc[battles.lang == "de", "model_a"] = "c"
    release = tmp_path / "missing-anchor"
    create_release(RunConfig(**values), battles, panel, release, version="v2")
    out = tmp_path / "partial"
    evaluate_release(release, ModelArgs(name="Dummy/new"), out)
    elo = metrics(out)["elo"]
    assert "rating" in elo and [group["group"] for group in elo["groups"]["lang"]] == [
        "en"
    ]
    entries = tmp_path / "partial-entries"
    add_submission(release, out, entries)
    grouped = submission_table(release, entries, breakdown="lang")
    failure = grouped.query("method == 'elo' and lang == 'de'").iloc[0]
    assert (
        "anchor" in failure.error
        and failure.error == elo["breakdown_errors"]["lang='de'"]
    )


def test_disconnected_winrate_release(tmp_path, arena):
    cfg, battles, panel = arena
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
    # Model c appears in the history, but the panel only selected panel-only and b.
    supplied = pd.DataFrame(
        dict(
            instruction_index=panel.battle_id, model="c", completion="candidate answer"
        )
    )
    historical_submission = tmp_path / "c"
    evaluate_release(
        winrate, ModelArgs(name="c"), historical_submission, model_outputs=supplied
    )
    assert add_submission(winrate, historical_submission, tmp_path / "entries").exists()
    assert list(metrics(historical_submission)) == ["pairwise_win_rate"]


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
        model={"baseline": ["c", "b"]},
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
    assignments = pd.read_parquet(release / "model_outputs.parquet")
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
    assert metrics(output)["pairwise_win_rate"]["num_wins"] == 4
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
    entries = tmp_path / "auto-added"
    command += ["--collection", str(entries)]
    with pytest.raises(ValueError, match="--collection requires scoring"):
        cli(command + ["--stage", "generate"])
    assert not replay.exists()
    replay.mkdir()  # The runner must choose a fresh directory.
    cli(command + ["--model.temperature", "0.8"])
    replay = tmp_path / "replay-1"
    assert set(submission_table(release, entries).model) == {"candidate"}
    assert metrics(replay) == metrics(output)
    for flag, error in (
        ("--model.baseline", "Extra inputs are not permitted"),
        ("--judge.model", "model, stage settings only"),
    ):
        with pytest.raises(ValueError, match=error):
            cli(command + [flag, "changed"])
    long_name = "candidate/" + "x" * 260
    evaluate_release(
        release,
        {"name": long_name},
        tmp_path / "long-name",
        model_outputs=outputs.assign(
            model=outputs.model.where(outputs.model != "candidate", long_name)
        ),
    )
    assert (tmp_path / "long-name/annotations.csv").is_file()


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
    requests = values["protocol"]["scoring"]["metrics"]
    requests[0]["parameters"].update(bootstrap_group="split_group", n_bootstraps=3)
    requests[1]["parameters"]["reference_min_battles"] = 1000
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
    ordinary = metrics(direct)
    assert "rating" in ordinary["elo"] and "error" in ordinary["soft_elo"]
    assert metrics(replay) == ordinary

    values["protocol"]["scoring"]["metrics"] = [{"metric": "pairwise_win_rate"}]
    cfg = RunConfig(**values)
    data = PreferenceData.from_battles(
        battles.drop(columns=["reference_pref", "split_group"])
    )
    unlabeled = tmp_path / "panel-only"
    prepare_release(cfg, LeaderboardSettings(version="v2"), unlabeled, data=data)
    assert (
        pd.read_parquet(unlabeled / "reference_battles.parquet").split_group.nunique()
        == 1
    )
    assert "outcomes.parquet" not in load_manifest(unlabeled)["files"]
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
    monkeypatch.setattr(PreparedModel, "materialize", no_inference)
    manifest = prepare_release(
        cfg, LeaderboardSettings(version="v1"), release, data=data
    )
    assert ("reference_battles.parquet" in manifest["files"]) == has_references
    evaluate_release(release, ModelArgs(name=cfg.model.name), replay)
    restored, options = release_inputs(release, manifest)
    python_replay = tmp_path / "python-replay"
    run_benchmark(cfg, data=restored, output_dir=python_replay, **options)
    assert metrics(python_replay) == metrics(replay)
    assert metrics(replay)["joint"] == metrics(direct)["joint"]
    if has_references:
        assert (
            metrics(replay)["frozen"]["rating"] == metrics(direct)["frozen"]["rating"]
        )


@pytest.mark.parametrize("baseline", [None, "b"])
def test_metrics_select_reference_preferences_independently(
    arena, tmp_path, monkeypatch, baseline
):
    cfg, battles, _ = arena
    # Recorded judgments favor A. The fixed-order dummy judge favors B.
    battles["reference_pref"] = 0.25
    data = PreferenceData.from_battles(battles)
    values = cfg.model_dump(exclude={"resolved_task"})
    values["model"] = dict(name="Dummy/candidate", baseline=baseline, temperature=0.7)
    values["judge"]["swap_mode"] = "fixed"
    values["protocol"]["baseline"] = {"strategy": "recorded_opponents"}
    recorded, annotated = values["protocol"]["scoring"]["metrics"][:2]
    recorded["name"], annotated["name"] = "recorded", "annotated"
    recorded["parameters"]["soft"] = True
    annotated["parameters"]["reference_pref_col"] = "pref"
    values["protocol"]["scoring"]["metrics"] = [recorded, annotated]
    board, direct, replay = [tmp_path / name for name in ("board", "direct", "replay")]
    settings = LeaderboardSettings(version="mixed")
    values["protocol"]["judge"]["annotate_references"] = True
    cfg = RunConfig(**values)
    run_benchmark(cfg, data=data, output_dir=direct)
    monkeypatch.setattr(PreparedModel, "materialize", no_inference)
    prepare_release(cfg, settings, board, data=data)
    evaluate_release(board, ModelArgs(name=cfg.model.name, temperature=0.7), replay)
    pd.testing.assert_frame_equal(
        pd.read_parquet(direct / "outcomes.parquet"),
        pd.read_parquet(replay / "outcomes.parquet"),
    )
    expected = metrics(direct)
    assert metrics(replay) == expected
    assert (
        expected["recorded"]["reference_ratings"]["b"]
        < expected["annotated"]["reference_ratings"]["b"]
    )

    values["protocol"]["judge"]["annotate_references"] = False
    monkeypatch.setattr(
        "judgearena.benchmarks.pairwise.judging.judge_configured_comparisons",
        lambda *a, **kw: pytest.fail("Rescoring judged the saved reference battles"),
    )
    history = pd.read_parquet(board / "reference_battles.parquet")
    rescored = tmp_path / "rescored"
    run_benchmark(
        RunConfig(**values),
        data=PreferenceData.from_battles(history),
        output_dir=rescored,
    )
    assert metrics(rescored) == expected


def test_missing_reference_pref_does_not_start_inference(arena, tmp_path, monkeypatch):
    cfg, battles, _ = arena
    values = cfg.model_dump(exclude={"resolved_task"})
    values["model"] = {"name": "Dummy/candidate"}
    values["protocol"]["baseline"] = {"strategy": "recorded_opponents"}
    requests = values["protocol"]["scoring"]["metrics"]
    requests[0]["parameters"]["reference_pref_col"] = "pref"
    component = tmp_path / "metric.py"
    component.write_text(
        "from judgearena.benchmarks.pairwise.scoring.metrics import PairwiseWinRateMetric\n"
        "class RequiresGold(PairwiseWinRateMetric):\n"
        "    def validate_references(self, battles, **kwargs):\n"
        "        battles['gold']\n"
    )
    values["protocol"]["scoring"]["metrics"] = [
        *requests,
        {"metric": f"{component}:RequiresGold", "name": "requires_gold"},
    ]
    data = PreferenceData.from_battles(battles)
    mixed = RunConfig(**values)
    run_benchmark(mixed, data=data, output_dir=tmp_path / "mixed")
    expected = metrics(tmp_path / "mixed")
    assert "gold" in expected["requires_gold"]["error"]
    assert "pref" in expected["elo"]["error"]
    assert "rating" in expected["soft_elo"]
    assert "winrate" in expected["pairwise_win_rate"]
    monkeypatch.setattr(PreparedModel, "materialize", no_inference)
    mixed_board = tmp_path / "mixed-board"
    prepare_release(mixed, LeaderboardSettings(version="mixed"), mixed_board, data=data)
    evaluate_release(mixed_board, mixed.model, tmp_path / "mixed-replay")
    assert metrics(tmp_path / "mixed-replay") == expected

    values["protocol"]["scoring"]["metrics"] = requests[:1]
    cfg = RunConfig(**values)
    cfg.model.name = "Dummy/unused"
    board = tmp_path / "board"
    prepare_release(cfg, LeaderboardSettings(version="v1"), board, data=data)
    with pytest.raises(ValueError, match="pref"):
        evaluate_release(board, cfg.model, tmp_path / "submission")
    with pytest.raises(ValueError, match="pref"):
        run_benchmark(cfg, data=data, output_dir=tmp_path / "direct")


def test_scoring_row_checksum(tmp_path):
    import numpy as np

    from judgearena.leaderboard.submissions import metric_data_checksum

    checksum_data = pd.DataFrame({"pref": [0.5, 0.75], "model": ["a", "b"]})
    checksum_path = tmp_path / "checksum.parquet"
    checksum_data.to_parquet(checksum_path, index=False)
    original = metric_data_checksum(checksum_path)
    checksum_data[["model", "pref"]].to_parquet(
        checksum_path, index=False, compression=None
    )
    assert metric_data_checksum(checksum_path) == original
    checksum_data.loc[0, "pref"] = np.nextafter(0.5, 1.0)
    checksum_data.to_parquet(checksum_path, index=False)
    assert metric_data_checksum(checksum_path) != original


def test_task_checker_replays_without_model_judge(tmp_path, monkeypatch):
    from judgearena.datasets.data import CompletionData

    check = tmp_path / "checks.py"
    check.write_text("""from judgearena.prompts.parsing import ParsedScore
def grade(rows):
    return rows.completion.eq(rows.expected).map(lambda ok: ParsedScore(float(ok)))
""")
    protocol = dict(
        runner="single_answer",
        generation={"mode": "single_turn_chat"},
        judge={"checker": f"{check}:grade"},
        scoring={"metrics": [{"metric": "mean_score"}]},
    )
    cfg = RunConfig(
        task="arena-hard-v0.1",
        protocol=protocol,
        model={"name": "Dummy/yes"},
        run={"store_root": str(tmp_path / "cache")},
    )
    data = CompletionData(
        pd.DataFrame({"instruction": ["Q1", "Q2"], "expected": ["yes", "no"]})
    )
    direct, release, replay = [
        tmp_path / name for name in ("direct", "release", "replay")
    ]
    run_benchmark(cfg, data=data, output_dir=direct)
    prepare_release(cfg, LeaderboardSettings(version="test"), release, data=data)
    check.unlink()
    monkeypatch.setattr(PreparedModel, "materialize", no_inference)
    evaluate_release(release, cfg.model, replay)
    assert metrics(replay) == metrics(direct)
    assert metrics(replay)["mean_score"]["score"] == 0.5
