"""Judge the supplied examples, then replay them as leaderboard submissions."""

import pandas as pd


def test_helpsteer3_judge(tmp_path, replay_judge):
    judge = "Dummy/score_A: 8 score_B: 5"
    folder = tmp_path / "preference"
    folder.mkdir()
    rows = pd.DataFrame(
        dict(
            context=[[{"role": "user", "content": "q"}]] * 3,
            response1="a",
            response2="b",
            overall_preference=[-3, 0, 2],
            domain="multilingual",
            language="german",
        )
    )
    rows.to_json(folder / "validation.jsonl.gz", lines=True, orient="records")
    data, metrics = replay_judge("helpsteer3", judge)
    assert data.model_outputs is None
    assert data.battles.reference_pref.tolist() == [0, 0.5, 1]
    assert metrics["meta_eval_agreement"]["all"]["n_complete"] == 3
