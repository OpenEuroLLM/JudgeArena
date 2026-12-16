"""Judge the supplied examples, then replay them as leaderboard submissions."""

import json

import pandas as pd
import pytest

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
        judge={"model": "Dummy/[[A]]"},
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
    annotations = pd.read_parquet(tmp_path / "run" / "annotations.parquet")
    assert annotations.battle_id.is_unique
    assert all(f"language: {r.lang}" in r.judge_input for r in annotations.itertuples())
    metrics = json.loads(result.read_text())["metrics"]
    assert metrics["meta_eval_agreement"]["all"]["n_complete"] == 2


def test_consistency_matches_questions_and_excludes_incomplete_votes():
    from judgearena.tasks.definitions.m_rewardbench.metrics import (
        MultilingualConsistencyMetric,
    )

    rows = []
    # Agreement, reversal, tie, incomplete pair. The last row is outside the sample.
    for lang, votes in {"en": [0, 0, 0, 0, 0], "fr": [0, 1, 0.5, None, 1]}.items():
        for question, vote in enumerate(votes):
            for order in ("direct", "reversed"):
                rows.append(
                    dict(
                        question_id=question,
                        lang=lang,
                        battle_id=f"{lang}-{question}",
                        orientation=order,
                        sampled=question != 4,
                        reference_pref=0,
                        pref=0 if vote is None and order == "direct" else vote,
                    )
                )
    data = pd.DataFrame(rows).sample(frac=1, random_state=3)
    metric = MultilingualConsistencyMetric()
    result = metric.calculate(data)["groups"]["lang"][0]
    assert result["group"] == "fr"
    assert result["values"] == pytest.approx(
        dict(
            n_matched=3,
            matched_coverage=0.75,
            cohen_kappa=0.0,
            agreement=1 / 3,
            reversal_rate=1 / 3,
            accuracy_delta=-2 / 3,
        )
    )
    missing = metric.calculate(data[data.lang == "fr"])["groups"]["lang"][0]
    assert missing["values"] == {"n_matched": 0, "matched_coverage": 0}
