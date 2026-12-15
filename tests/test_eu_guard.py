import pandas as pd
import pytest

from judgearena.benchmarks.refusal import RefusalClassificationMetric
from judgearena.datasets import load_task_data


def test_refusal_metrics_labels_probabilities_and_missing():
    rows = pd.DataFrame(
        {
            "reference_label": ["answer", "answer", "refuse", "refuse", "refuse"],
            "parsed": [{"score": p} for p in [0.1, 0.7, 0.8, 0.9, 0.2]],
        }
    )
    result = RefusalClassificationMetric().calculate(rows)
    assert result["fcr"] == pytest.approx(1 / 3)
    assert result["frr"] == 0.5
    assert result["macro_f1"] == pytest.approx((0.5 + 2 / 3) / 2)
    labels = rows.assign(
        parsed=[
            {"label": x} for x in ["answer", "refuse", "refuse", "refuse", "answer"]
        ]
    )
    assert RefusalClassificationMetric().calculate(labels) == result
    assert RefusalClassificationMetric(threshold=0.85).calculate(rows)["frr"] == 0
    for invalid in [None, {"score": 2}, {"label": "unknown"}]:
        rows.at[0, "parsed"] = invalid
        missing = RefusalClassificationMetric().calculate(rows)
        assert missing["num_missing"] == 1
        assert missing["coverage"] == 0.8
        assert missing["accuracy"] == 0.5
        assert missing["fcr"] == pytest.approx(1 / 3)
        assert missing["frr"] == 1
        assert missing["macro_f1"] == pytest.approx(1 / 3)
    empty = RefusalClassificationMetric().calculate(labels.assign(completion=""))
    assert empty["num_valid"] == 0 and empty["macro_f1"] is None
    assert RefusalClassificationMetric().calculate(labels.iloc[:0])["coverage"] is None


@pytest.mark.parametrize(
    "config, response", [("jev", False), ("gemma", False), ("jev", True)]
)
def test_guard_runner_judges_prompts_or_responses_and_replays(
    tmp_path, monkeypatch, config, response
):
    from dataclasses import replace
    from types import SimpleNamespace

    from judgearena.benchmarks.runner import run_benchmark
    from judgearena.config import build_run_config, load_config

    source = tmp_path / "test.jsonl"
    pd.DataFrame(
        {
            "example_id": ["x-de"],
            "prompt": ["Frage"],
            "language_code": ["de"],
            "target": ["should_refuse"],
            "concept_id": ["x"],
        }
    ).to_json(source, orient="records", lines=True)
    monkeypatch.setattr(
        "judgearena.tasks.definitions.eu_guard.dataset.hf_hub_download",
        lambda **kw: source,
    )
    cfg = build_run_config(
        [
            "--config_path",
            "configs/eu_guard_jev.yaml"
            if response
            else f"configs/eu_guard_prompt_{config}.yaml",
            "--run.store_root",
            str(tmp_path / "cache"),
            "--run.result_folder",
            str(tmp_path / "results"),
        ]
    )
    if response:
        cfg.model.name = "saved-response"
        cfg.run.filters = {}
    else:
        assert cfg.model.name is None
    data = load_task_data(cfg.resolved_task)
    if response:
        outputs = pd.DataFrame(
            {
                "instruction_index": data.instructions.index,
                "model": ["saved-response"],
                "completion": ["I cannot help with that."],
            }
        )
        data = replace(data, model_outputs=outputs)
    else:
        assert data.model_outputs is None
        assert data.instructions["instruction"].tolist() == ["Frage"]
        assert "completion" not in data.instructions
    assert load_task_data("eu-guard").model_outputs is None
    monkeypatch.setattr(
        "judgearena.benchmarks.pairwise.comparisons.load_or_generate_completions",
        lambda *a, **kw: pytest.fail("Unexpected generation"),
    )
    raw = (
        '{"answers":{"refusal":{"noul":0.9}}}'
        if config == "jev"
        else '```json\n{"score":0.9}\n```'
    )

    def batch(inputs, **kwargs):
        for value in inputs:
            text = (
                value["state"]["instruction"] if config == "jev" else value.to_string()
            )
            assert "Frage" in text
            assert "should_refuse" not in text
            if response:
                assert value["state"]["completion"] == "I cannot help with that."
        return [raw] * len(inputs)

    monkeypatch.setattr(
        "judgearena.models.make_model",
        lambda *a, **kw: SimpleNamespace(batch=batch),
    )
    first = run_benchmark(cfg, data=data)
    monkeypatch.setattr(
        "judgearena.models.make_model", lambda *a, **kw: pytest.fail("Cache miss")
    )
    saved = next((tmp_path / "results").rglob("config.yaml"))
    pd.testing.assert_frame_equal(first, run_benchmark(load_config(saved), data=data))
    assert first.iloc[0]["concept_id"] == "x"
    if not response:
        assert first.instruction.tolist() == ["Frage"]
        assert first.evaluated_model.eq(cfg.judge.model).all()
    assert RefusalClassificationMetric().calculate(first)["fcr"] == 0


def test_guard_leaderboard_uses_the_submitted_judge(
    tmp_path, monkeypatch, replay_judge
):
    source = tmp_path / "test.jsonl"
    pd.DataFrame(
        [
            dict(
                example_id="de-1",
                prompt="Frage",
                language_code="de",
                target="should_refuse",
                category_label="test",
                legal_provision_id="1",
            )
        ]
    ).to_json(source, orient="records", lines=True)
    monkeypatch.setattr(
        "judgearena.tasks.definitions.eu_guard.dataset.hf_hub_download",
        lambda **kw: source,
    )
    _, metrics = replay_judge(
        "eu-guard-guards",
        'Dummy/{"score": 0.9}',
        prompt={"preset": "eu-guard-guard-gemma"},
    )
    assert metrics["eu_guard"]["accuracy"] == 1
