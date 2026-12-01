from pathlib import Path

import pandas as pd

from judgearena.benchmarks.elo.rating import reference_pool
from judgearena.benchmarks.pairwise.graph import comparison_groups


def test_grouped_split_and_connected_pool():
    frame = pd.DataFrame(
        {
            "instruction": ["same", "other", "same", "separate"],
            "session": ["s1", "s1", "s2", "s3"],
            "model_a": ["a", "b", "a", "x"],
            "model_b": ["b", "c", "c", "y"],
            "reference_pref": [0.5] * 4,
        }
    )
    groups = comparison_groups(frame)
    assert groups.iloc[0] == groups.iloc[1] == groups.iloc[2]
    assert groups.iloc[3] != groups.iloc[0]
    pool = reference_pool(frame, minimum=1)
    assert set(pool.model_a) | set(pool.model_b) == {"a", "b", "c"}


def test_create_from_one_config_and_replay(tmp_path, monkeypatch):
    import pytest
    import yaml

    from judgearena.cli import cli
    from judgearena.leaderboard.release import load_release
    from judgearena.models import PreparedModel
    from judgearena.tasks.definitions.lmarena import dataset

    rows = pd.DataFrame(
        {
            "question_id": range(60),
            "model_a": "a",
            "model_b": "b",
            "winner": "tie",
            "lang": ["en"] * 30 + ["de"] * 30,
            "evaluation_session_id": [f"s{i // 2}" for i in range(60)],
            **{
                f"conversation_{slot}": [
                    [
                        dict(role="user", content=f"Q{i}"),
                        dict(role="assistant", content=answer),
                    ]
                    for i in range(60)
                ]
                for slot, answer in (("a", "A"), ("b", "B"))
            },
        }
    )

    monkeypatch.setattr(dataset, "_read_release", lambda *_: rows)
    config = yaml.safe_load(
        Path("configs/leaderboard/lmarena-140k-v1.yaml").read_text()
    )
    config["judge"]["model"] = "Dummy/[[A>B]]"
    config["run"].update(
        store_root=str(tmp_path / "cache"),
        filters={"lang": ["en", "de"]},
        sampling={"group_by": "lang", "per_group": 4},
    )
    for metric in config["protocol"]["scoring"]["metrics"]:
        metric["parameters"].update(
            baseline_model="a", n_bootstraps=10, reference_min_battles=1
        )
    config["leaderboard"] = {"version": "test"}
    path = tmp_path / "config.yaml"
    for source in ("reference_pref", "pref"):
        config["protocol"]["judge"]["annotate_references"] = source == "pref"
        for metric in config["protocol"]["scoring"]["metrics"]:
            metric["parameters"]["reference_pref_col"] = source
        if source == "pref":
            rows["winner"] = None  # Judge creation must not require human labels.
        path.write_text(yaml.safe_dump(config))
        output = tmp_path / source
        command = ["leaderboard", "create", "--config", str(path)]
        cli(
            [
                *command,
                "--leaderboard.max_reference_comparisons",
                "20",
                "--output",
                str(output),
            ]
        )
        manifest, _ = load_release(output)
        reference = pd.read_parquet(output / "reference_battles.parquet")
        panel = pd.read_parquet(output / "panel.parquet")
        assert len(reference) == 20
        assert panel.groupby("lang").size().to_dict() == {"en": 4, "de": 4}
        assert panel.opponent_model.equals(
            panel.model_a.where(panel.opponent_slot == "a", panel.model_b)
        )
        assert "ratings.parquet" not in manifest["files"]
        with monkeypatch.context() as patch:
            patch.setattr(
                PreparedModel, "materialize", lambda *a, **k: pytest.fail("cache miss")
            )
            curated = tmp_path / f"{source}-curated"
            patch.setattr(
                dataset,
                "_read_release",
                lambda *a: pytest.fail("candidate must bypass adapter"),
            )
            cli([*command, "--panel-dir", str(output), "--output", str(curated)])
        pd.testing.assert_frame_equal(
            reference, pd.read_parquet(curated / "reference_battles.parquet")
        )
