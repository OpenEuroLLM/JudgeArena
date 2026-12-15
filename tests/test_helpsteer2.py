"""Judge the supplied examples, then replay them as leaderboard submissions."""

import pandas as pd


def test_helpsteer2_judge(tmp_path, replay_judge):
    judge = 'Dummy/{"score": 3}'
    rows = pd.DataFrame(
        dict(prompt=["q", "q"], response=["good", "bad"], helpfulness=[4, 0])
    )
    rows.to_json(tmp_path / "validation.jsonl.gz", lines=True, orient="records")
    _, metrics = replay_judge("helpsteer2", judge)
    assert metrics["helpfulness_agreement"]["mae"] == 2
