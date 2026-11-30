"""Saved candidate answers for later evaluation, without judged metrics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from judgearena.artifacts import filenames
from judgearena.artifacts.evaluation import file_checksum, verify_files
from judgearena.artifacts.run import read_metric_data
from judgearena.datasets.data import restore_nested_columns

if TYPE_CHECKING:
    from judgearena.config import RunConfig


def save_generation(
    folder: str | Path,
    cfg: RunConfig,
    instructions: pd.DataFrame,
    answers: pd.DataFrame,
) -> Path:
    """Save answers keyed by instruction index and return the generation manifest path."""
    folder = Path(folder)
    answers.rename_axis("instruction_index").reset_index().to_parquet(
        folder / filenames.ANSWERS, index=False
    )
    instructions.to_parquet(folder / filenames.INSTRUCTIONS)
    payload = dict(
        schema_version=1,
        model=cfg.model.name,
        generation_kwargs=cfg.model.evaluated_generation_kwargs(),
        files={
            str(p.relative_to(folder)): file_checksum(p)
            for p in folder.rglob("*")
            if p.is_file() and p.suffix != ".log" and p != folder / filenames.GENERATION
        },
    )
    target = folder / filenames.GENERATION
    target.write_text(json.dumps(payload, indent=2) + "\n")
    return target


def read_answers(
    path: str | Path, cfg: RunConfig, instructions: pd.DataFrame
) -> pd.DataFrame:
    """Read one completion per selected instruction and verify any generation manifest."""
    path = Path(path)
    manifest = path.parent / filenames.GENERATION
    if manifest.exists():
        saved = json.loads(manifest.read_text())
        if (
            saved.get("schema_version") != 1
            or not {filenames.ANSWERS, filenames.INSTRUCTIONS, filenames.CONFIG}
            <= saved.get("files", {}).keys()
        ):
            raise ValueError("Incomplete generation manifest")
        verify_files(path.parent, saved["files"])
        if path.name != filenames.ANSWERS:
            raise ValueError(f"Generation manifest requires {filenames.ANSWERS}")
        if saved["model"] != cfg.model.name:
            raise ValueError("Saved answers belong to a different model")
        original = pd.read_parquet(path.parent / filenames.INSTRUCTIONS)
        if original.to_json(orient="split") != instructions.to_json(orient="split"):
            raise ValueError("Saved answers belong to different instructions")
    answers = read_metric_data(path)
    if "messages" in answers:
        answers["messages"] = restore_nested_columns(
            answers.filter(items=["messages"])
        )["messages"]
    if not {"instruction_index", "model", "completion"} <= set(answers):
        raise ValueError(
            "Saved answers require instruction_index, model and completion"
        )
    answers = answers.loc[answers.model == cfg.model.name]
    if (
        answers.instruction_index.duplicated().any()
        or set(answers.instruction_index) != set(instructions.index)
        or answers.completion.isna().any()
    ):
        raise ValueError("Saved answers must cover the selected instructions exactly")
    return answers
