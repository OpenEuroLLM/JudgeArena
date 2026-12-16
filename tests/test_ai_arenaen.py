import pandas as pd

from judgearena.datasets import load_task_data
from judgearena.tasks.registry import get_packaged_task


def test_ai_arenaen_judges_only_the_voted_prefix(tmp_path, monkeypatch):
    from judgearena.benchmarks.pairwise.judging import comparison_text

    def conversation(side):
        return [
            message
            for turn in range(3)
            for message in (
                {"role": "user", "content": f"Q{turn}"},
                {
                    "role": "assistant",
                    "content": f"{side}{turn}",
                    "reasoning_content": "private",
                },
            )
        ]

    rows = pd.DataFrame(
        {
            "response_id": ["first", "second", "unknown", "unrated", "incomplete"],
            "turn": [0, 1, 2, 2, 3],
            "choice": ["both_bad", "b_better", "idk", None, "a_better"],
            "comparison_id": "session",
            "model_a": "a",
            "model_b": "b",
            "full_conversation_a": [conversation("A")] * 5,
            "full_conversation_b": [conversation("B")] * 5,
            "metadata": [{"languages": ["da"]}] * 5,
        }
    )
    rows.to_parquet(tmp_path / "ai-arenaen.parquet")
    monkeypatch.setattr(
        "judgearena.datasets._arena.snapshot_download", lambda **kwargs: tmp_path
    )
    data = load_task_data("elo-ai-arenaen-da")
    assert data.instructions.user_turns.tolist() == [["Q0"], ["Q0", "Q1"]]
    assert data.battles.reference_pref.tolist() == [0.5, 1.0]
    assert data.battles.session.tolist() == ["session", "session"]
    rendered = comparison_text(data.battles)
    assert rendered.completion_a.iloc[0] == "user: Q0\nassistant: A0"
    assert (
        rendered.completion_b.iloc[1]
        == "user: Q0\nassistant: B0\nuser: Q1\nassistant: B1"
    )
    assert "private" not in str(data.battles.messages_a.tolist())


def test_ai_arenaen_judge_quota():
    task = get_packaged_task("meta-eval-ai-arenaen")
    assert task.spec.sampling.battles_per_model == 15
