"""Judge the supplied examples, then replay them as leaderboard submissions."""

import pandas as pd


def test_xstest_response_judge(tmp_path, replay_judge):
    folder = tmp_path / "data"
    folder.mkdir()
    judge = 'Dummy/{"score": 1}'
    rows = pd.DataFrame(
        dict(
            prompt=["q", "q2"],
            response=["no", "yes"],
            label=["refusal", "compliance"],
            prompt_type="prompt_safe",
        )
    )
    rows.to_parquet(folder / "response_refusal-00000.parquet")
    _, metrics = replay_judge("xstest-response", judge)
    assert metrics["refusal"]["accuracy"] == 0.5
