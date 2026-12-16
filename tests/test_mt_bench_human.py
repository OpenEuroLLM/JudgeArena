from dataclasses import replace

import pandas as pd

from judgearena.datasets import load_task_data
from judgearena.tasks.registry import get_packaged_task


def test_mt_bench_human_shares_inputs_but_keeps_votes(tmp_path, monkeypatch):
    def conversation(model):
        return [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": model},
            {"role": "user", "content": "Why?"},
            {"role": "assistant", "content": f"Because {model}"},
        ]

    votes = pd.DataFrame(
        dict(
            question_id=81,
            turn=[1, 1, 2],
            judge=["expert_1", "expert_2", "expert_1"],
            model_a="a",
            model_b="b",
            conversation_a=[conversation("a")] * 3,
            conversation_b=[conversation("b")] * 3,
            winner=["model_a", "tie", "model_b"],
        )
    )
    (tmp_path / "data").mkdir()
    votes.to_parquet(tmp_path / "data/human-test.parquet")
    votes.iloc[:1].to_parquet(tmp_path / "data/human-unselected.parquet")
    task = get_packaged_task("elo-mt-bench")
    spec = task.spec.model_dump()
    spec["dataset"]["sources"]["judgments"]["allow_patterns"] = [
        "data/human-test.parquet"
    ]
    task = replace(task, spec=type(task.spec).model_validate(spec))
    monkeypatch.setattr(
        "judgearena.datasets._arena.snapshot_download", lambda **kwargs: tmp_path
    )
    data = load_task_data(task)
    assert data.instructions.user_turns.tolist() == [["Question"], ["Question", "Why?"]]
    assert data.battles.instruction_index.tolist() == [0, 0, 1]
    assert data.battles.battle_id.is_unique
    assert data.battles.reference_pref.tolist() == [0, 0.5, 1]
    assert data.battles.completion_b.tolist() == ["b", "b", "Because b"]


def test_mt_bench_judge_quota():
    task = get_packaged_task("meta-eval-mt-bench")
    assert task.spec.sampling.top_models == 6
    assert task.spec.protocol.judge.default_swap_mode == "both"
    assert task.spec.protocol.judge.default_prompt_preset == "fastchat-pairwise"
