"""Register this task family's reusable components."""

from dataclasses import replace
from pathlib import Path

from judgearena.benchmarks.scoring import register_metric
from judgearena.datasets.registry import register_dataset
from judgearena.prompts.parsing import register_parser, resolve_judge_parser
from judgearena.prompts.registry import (
    JudgePromptPreset,
    ResolvedJudgePrompt,
    build_chat_prompt_template,
    register_prompt,
)
from judgearena.tasks.definitions.wildbench.dataset import WildBenchAdapter
from judgearena.tasks.definitions.wildbench.metrics import (
    EMPTY_ANSWER,
    WildBenchRewardMetric,
    WildBenchRewardMixMetric,
    WildBenchScoreMetric,
    shorten,
)

HERE = Path(__file__).resolve().parent

register_parser("wildbench-reward", resolve_judge_parser(f"{HERE}/parsers.py:REWARD"))
register_parser("wildbench-score", resolve_judge_parser(f"{HERE}/parsers.py:SCORE"))


def configure_prompt(
    prompt: ResolvedJudgePrompt, *, template_file: str | None = None
) -> ResolvedJudgePrompt:
    """Apply the WildBench word limit only to the text shown to the judge."""
    if template_file:
        prompt = replace(
            prompt,
            user_prompt_template=Path(template_file).read_text(),
            user_path=template_file,
        )
    template = build_chat_prompt_template(prompt)
    fields = tuple(template.input_variables)

    def render(row: dict):
        values = {}
        for field in fields:
            values[field] = row[field] if field == "checklist" else shorten(row[field])
            if (
                field in ("completion_a_text", "completion_b_text")
                and not values[field].strip()
            ):
                values[field] = EMPTY_ANSWER
        return template.invoke(values)

    return replace(prompt, required_fields=fields, render_input=render)


for name, mode in (
    ("wildbench-score", "single_answer"),
    ("wildbench-reward", "pairwise"),
):
    register_prompt(
        JudgePromptPreset(
            name=name,
            parser=resolve_judge_parser(name),
            judging_mode=mode,
            user_file=str(HERE / "prompts" / f"{name}.txt"),
            configure=configure_prompt,
            option_files=("template_file",),
        )
    )

register_dataset("wildbench")(WildBenchAdapter)


register_metric("wildbench_reward")(WildBenchRewardMetric)
register_metric("wildbench_reward_mix")(WildBenchRewardMixMetric)
register_metric("wildbench_score")(WildBenchScoreMetric)
