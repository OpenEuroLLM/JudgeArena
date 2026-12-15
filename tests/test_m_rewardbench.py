"""Judge the supplied examples, then replay them as leaderboard submissions."""

import json

import pandas as pd

from judgearena.benchmarks.meta_eval.runner import prepare_meta_eval
from judgearena.benchmarks.runner import run_benchmark
from judgearena.config import RunConfig


def test_reference_sampling_keeps_translations_and_same_source_answers(
    tmp_path, monkeypatch
):
    pairs = pd.DataFrame(
        dict(
            id=[1, 2],
            prompt=["q1", "q2"],
            chosen="good",
            rejected="bad",
            chosen_model="human",
            rejected_model="human",
            subset="chat",
        )
    )
    en, fr = tmp_path / "eng_Latn", tmp_path / "fra_Latn"
    en.mkdir()
    fr.mkdir()
    pairs.to_json(en / "filtered.json", orient="records", lines=True)
    pairs.rename(columns={"subset": "source"}).assign(
        language="fr", category="Chat"
    ).to_parquet(fr / "test-0.parquet")
    monkeypatch.setattr(
        "judgearena.datasets._arena.snapshot_download", lambda **kw: str(tmp_path)
    )
    cfg = RunConfig(
        task="m-rewardbench",
        judge={"model": "Dummy/score_A: 9 score_B: 1"},
        run={
            "sampling": {"method": "random", "limit": 1},
            "store_root": str(tmp_path / "cache"),
        },
    )
    prepared = prepare_meta_eval(cfg)
    assert len(prepared.reference_pool) == 4
    for row in prepared.reference_pool.itertuples():
        assert (row.completion_a, row.completion_b)[int(row.reference_pref)] == "good"
    assert prepared.sample.question_id.nunique() == 1
    assert set(prepared.sample.lang) == {"en", "fr"}
    result = run_benchmark(cfg, prepared=prepared, output_dir=tmp_path / "run")
    metrics = json.loads(result.read_text())["metrics"]
    assert metrics["meta_eval_agreement"]["all"]["n_complete"] == 2
