"""Run a submission with the release's frozen inputs and evaluation settings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import yaml

from judgearena.artifacts import filenames
from judgearena.artifacts.run import file_checksum, verify_files
from judgearena.benchmarks.runner import run_benchmark
from judgearena.config import (
    CandidateModelArgs,
    PreparationConfig,
    load_config,
)
from judgearena.leaderboard.release import (
    load_manifest,
    release_inputs,
)
from judgearena.leaderboard.submissions import (
    add_submission,
    load_evaluation,
    result_rows,
)
from judgearena.log import get_logger

if TYPE_CHECKING:
    from judgearena.config import RunStage


logger = get_logger(__name__)


def _verify_release_answers(
    answers: str | Path, model: CandidateModelArgs, identity: dict[str, Any]
) -> None:
    """Bind saved answers to the release version and file checksums before replay."""
    path = Path(answers)
    generated = path.parent / filenames.GENERATION
    receipt = path.parent / filenames.SUBMISSION_RECEIPT
    if generated.is_file():
        source = json.loads(generated.read_text()).get("release")
        if source is None:
            raise ValueError("Saved generation has no leaderboard release identity")
        if source != identity:
            raise ValueError("Saved answers belong to a different leaderboard release")
        return  # read_answers verifies the generation files and model name.
    if not receipt.is_file():
        raise ValueError(
            "Leaderboard answers require generation.json or a submission release.json"
        )
    saved = json.loads(receipt.read_text())
    if any(saved.get(key) != value for key, value in identity.items()):
        raise ValueError("Saved answers belong to a different leaderboard release")
    files = saved.get("submission_files", {})
    required = {filenames.ANSWERS, filenames.CONFIG}
    if path.name != filenames.ANSWERS or not required <= files.keys():
        raise ValueError("Submission receipt does not cover the saved answers")
    verify_files(path.parent, {name: files[name] for name in required})
    original = yaml.safe_load((path.parent / filenames.CONFIG).read_text())
    if original["model"]["name"] != model.name:
        raise ValueError("Saved answers belong to a different model")


def evaluate_release(
    release: str | Path,
    model: CandidateModelArgs | dict[str, Any],
    output: str | Path,
    *,
    model_outputs: pd.DataFrame | None = None,
    stage: RunStage = "evaluate",
    answers: str | Path | None = None,
    store_root: str | Path | None = None,
    collection: str | Path | None = None,
) -> Path | pd.DataFrame:
    """Run a candidate against frozen inputs and return its metric rows.

    The generate stage returns the path to a generation manifest carrying the
    release identity so the answers can be evaluated later.
    """
    if collection is not None and stage == "generate":
        raise ValueError("--collection requires scoring. Omit it for --stage generate.")
    release = Path(release)
    manifest = load_manifest(release)
    if isinstance(model, CandidateModelArgs):
        model = model.model_dump(exclude_unset=True)
    candidate = CandidateModelArgs.model_validate(model, extra="forbid")
    if not candidate.name or candidate.name in manifest["opponent_models"]:
        raise ValueError("Submission needs a new model/checkpoint name")
    prepared = load_config(
        release / filenames.EXECUTION_DIR / filenames.CONFIG,
        settings_cls=PreparationConfig,
    )
    cfg = prepared.for_submission(candidate, stage=stage, answers=answers)
    if store_root is not None:
        cfg.run.store_root = str(Path(store_root).resolve())
    if model_outputs is not None:
        if cfg.resolved_protocol.evaluate == "judge":
            raise ValueError("Judge evaluation uses the release’s existing examples")
        model_outputs = model_outputs.loc[model_outputs.model == candidate.name]
    identity = {key: manifest[key] for key in ("version", "files")}
    if answers is not None:
        _verify_release_answers(answers, cfg.model, identity)
    data, options = release_inputs(
        release, manifest, cfg=cfg, model_outputs=model_outputs
    )
    result_path = run_benchmark(cfg, data=data, output_dir=output, **options)
    if stage == "generate":
        generated = json.loads(result_path.read_text())
        generated["release"] = identity
        result_path.write_text(json.dumps(generated, indent=2) + "\n")
        return result_path

    evaluation = load_evaluation(result_path)
    output = result_path.parent
    (output / filenames.SUBMISSION_RECEIPT).write_text(
        json.dumps(
            dict(
                version=manifest["version"],
                files=manifest["files"],
                submission_files={
                    **evaluation["files"],
                    result_path.name: file_checksum(result_path),
                },
            ),
            indent=2,
        )
        + "\n"
    )
    logger.info("Results written to %s", output.resolve())
    if collection is not None:
        entry = add_submission(release, output, collection)
        logger.info("Submission added to %s", entry)
    return pd.DataFrame(result_rows(evaluation))
