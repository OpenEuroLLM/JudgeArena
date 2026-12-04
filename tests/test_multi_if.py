import json
import os

import pandas as pd
import pytest

from judgearena.artifacts import filenames
from judgearena.config import PreparationConfig
from judgearena.datasets.data import CompletionData
from judgearena.leaderboard.evaluate import evaluate_release
from judgearena.leaderboard.release import prepare_release
from judgearena.leaderboard.settings import LeaderboardSettings
from judgearena.models import PreparedModel
from judgearena.tasks.definitions.multi_if.benchmark import TurnAccuracy


def test_turn_denominators():
    ok = {"strict": [True], "loose": [True]}
    partial = {"strict": [True, False], "loose": [True, True]}
    rows = pd.DataFrame(
        {
            "parsed": [
                {"details": {"turns": turns}} for turns in ([ok, ok], [ok, partial, ok])
            ]
        }
    )
    scores = TurnAccuracy().calculate(rows)
    assert scores["turn_2"]["strict_instruction_accuracy"] == 2 / 3
    assert scores["turn_3"]["prompts"] == 1


@pytest.mark.skipif(
    not os.getenv("MULTI_IF_ROOT"), reason="Requires the official Multi-IF checker"
)
def test_multi_if_saved_conversations(tmp_path, monkeypatch):
    rule = {
        "instruction_id_list": ["keywords:existence"],
        "kwargs": [{"keywords": ["hello"]}],
    }
    data = CompletionData(
        pd.DataFrame(
            [
                dict(
                    lang=lang,
                    instruction="Q",
                    user_turns=["Q"] * n,
                    rules=json.dumps([rule] * n),
                )
                for lang, n in [("fr", 2), ("en", 3)]
            ]
        )
    )
    cfg = PreparationConfig(
        task="multi-if-eu", run={"store_root": str(tmp_path / "cache")}
    )
    release = tmp_path / "release"
    prepare_release(cfg, LeaderboardSettings(version="test"), release, data=data)
    model = {"name": "Dummy/hello"}
    generated = evaluate_release(release, model, tmp_path / "gen", stage="generate")
    monkeypatch.setattr(
        PreparedModel, "materialize", lambda *_: pytest.fail("Unexpected inference")
    )
    out = tmp_path / "result"
    evaluate_release(release, model, out, answers=generated.parent / filenames.ANSWERS)
    scores = json.loads((out / filenames.RESULTS).read_text())["metrics"][
        "instruction_following"
    ]
    assert scores["turn_2"]["overall"] == scores["turn_3"]["overall"] == 1
    assert scores["turn_3"]["prompts"] == 1
