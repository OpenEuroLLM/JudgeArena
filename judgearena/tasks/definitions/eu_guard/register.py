"""Register EU-Guard data and reusable judge bundles."""

from pathlib import Path

from judgearena.datasets.registry import register_dataset
from judgearena.prompts import JudgePromptPreset, register_prompt
from judgearena.tasks.definitions.eu_guard.dataset import EUGuardAdapter

register_dataset("eu_guard")(EUGuardAdapter)

for name in ("guard-jev", "guard-gemma", "refusal-jev"):
    register_prompt(
        JudgePromptPreset.from_file(
            f"eu-guard-{name}", Path(__file__).parent / "prompts" / f"{name}.yaml"
        )
    )
