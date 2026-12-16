"""Judge the supplied examples, then replay them as leaderboard submissions."""

import json

import pandas as pd

from judgearena.benchmarks.runner import run_benchmark
from judgearena.config import RunConfig


def test_judgebench_judge(tmp_path, replay_judge):
    folder = tmp_path / "data"
    folder.mkdir()
    judge = "Dummy/[[A>B]] is wrong. Final: [[B>A]]"
    rows = pd.DataFrame(
        dict(
            question=["q", "q2"],
            pair_id=["p", "p2"],
            response_A="a",
            response_B="b",
            label=["A>B", "B>A"],
            source="math",
        )
    )
    rows.to_json(folder / "gpt-00000.jsonl", lines=True, orient="records")
    data, metrics = replay_judge("judgebench", judge)
    assert data.battles.reference_pref.tolist() == [0, 1]
    assert metrics["judgebench_accuracy"]["n"] == 2
    assert metrics["judgebench_accuracy"]["num_unparsed"] == 0
    judged = pd.read_parquet(tmp_path / "direct" / "battles.parquet")
    assert judged.loc[judged.orientation == "direct", "pref"].gt(0.5).all()
    assert metrics["judgebench_accuracy"]["accuracy"] == 0


def test_anonymous_pairs_support_independent_scores(tmp_path):
    from judgearena.datasets.data import PreferenceData

    pairs = PreferenceData.from_battles(
        pd.DataFrame(
            [
                dict(
                    source="math",
                    split="gpt",
                    instruction="q",
                    completion_a="one",
                    completion_b="two",
                    reference_pref=0,
                )
            ]
        )
    )
    cfg = RunConfig(
        task="judgebench",
        judge={
            "model": 'Dummy/{"score": 3}',
            "prompt": {
                "judging_mode": "single_answer",
                "parser": "json-score",
                "user": "Rate {completion}",
            },
        },
        run={"store_root": str(tmp_path / "cache")},
    )
    report = run_benchmark(cfg, data=pairs, output_dir=tmp_path / "independent")
    assert (
        json.loads(report.read_text())["metrics"]["judgebench_accuracy"]["num_unparsed"]
        == 0
    )
