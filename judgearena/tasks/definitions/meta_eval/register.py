"""Register this task family's reusable components."""

from judgearena.prompts.parsing import JUDGE_PARSERS
from judgearena.prompts.registry import (
    JudgePromptPreset,
    register_prompt,
)

register_prompt(
    JudgePromptPreset(
        name="meta-eval-pair-score",
        parser=JUDGE_PARSERS["meta-eval-score"],
        system_file="system-prompt.txt",
        user_file="prompt.txt",
        output_format_file="integer-score-output.txt",
    )
)
