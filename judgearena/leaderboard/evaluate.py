"""Run a submission with the release's frozen inputs and evaluation settings."""

import json
from pathlib import Path

import pandas as pd
import yaml

from judgearena.artifacts.evaluation import load_evaluation, verify_files
from judgearena.benchmarks.registry import resolve_benchmark
from judgearena.benchmarks.runner import run_benchmark
from judgearena.config import (
    CandidateModelArgs,
    PreparationConfig,
    load_config,
)
from judgearena.leaderboard.release import (
    bootstrap_settings,
    checksum,
    load_manifest,
)
from judgearena.leaderboard.submissions import result_rows


def _verify_release_answers(answers, model, identity):
    path = Path(answers)
    generated = path.parent / "generation.json"
    receipt = path.parent / "release.json"
    if generated.is_file():
        source = json.loads(generated.read_text()).get("release")
        if source is None:
            raise ValueError("Saved generation has no leaderboard release identity")
        if source != identity:
            raise ValueError("Saved answers belong to a different leaderboard release")
        return  # read_answers verifies the generation manifest and model settings.
    if not receipt.is_file():
        raise ValueError(
            "Leaderboard answers require generation.json or a submission release.json"
        )
    saved = json.loads(receipt.read_text())
    if any(saved.get(key) != value for key, value in identity.items()):
        raise ValueError("Saved answers belong to a different leaderboard release")
    files = saved.get("submission_files", {})
    required = {"answers.parquet", "config.yaml"}
    if path.name != "answers.parquet" or not required <= files.keys():
        raise ValueError("Submission receipt does not cover the saved answers")
    verify_files(path.parent, {name: files[name] for name in required})
    original = CandidateModelArgs.model_validate(
        yaml.safe_load((path.parent / "config.yaml").read_text())["model"]
    )
    if (
        original.name != model.name
        or original.evaluated_generation_kwargs() != model.evaluated_generation_kwargs()
    ):
        raise ValueError("Saved answers have different model generation settings")


def evaluate_release(
    release,
    model,
    output,
    *,
    model_outputs=None,
    stage="evaluate",
    answers=None,
    store_root=None,
):
    """Vary candidate settings; delegate generation, judging and metrics to the runner."""
    release = Path(release)
    manifest = load_manifest(release)
    if isinstance(model, CandidateModelArgs):
        model = model.model_dump(exclude_unset=True)
    candidate = CandidateModelArgs.model_validate(model, extra="forbid")
    if not candidate.name or candidate.name in manifest.get("model_names", []):
        raise ValueError("Submission needs a new model/checkpoint name")
    prepared = load_config(
        release / "execution/config.yaml", settings_cls=PreparationConfig
    )
    cfg = prepared.for_submission(candidate, stage=stage, answers=answers)
    if store_root is not None:
        cfg.run.store_root = str(Path(store_root).resolve())
    if model_outputs is not None:
        model_outputs = model_outputs.loc[model_outputs.model == candidate.name]
    identity = {key: manifest[key] for key in ("version", "files")}
    if answers is not None:
        _verify_release_answers(answers, cfg.model, identity)
    adapter = resolve_benchmark(cfg.resolved_task).adapter
    data, options = adapter.read_inputs(
        release, manifest, model_outputs=model_outputs, cfg=cfg
    )
    result_path = run_benchmark(cfg, data=data, output_dir=output, **options)
    if stage == "generate":
        generated = json.loads(result_path.read_text())
        generated["release"] = identity
        result_path.write_text(json.dumps(generated, indent=2) + "\n")
        return result_path

    evaluation = load_evaluation(result_path)
    for method in manifest["rating_metrics"]:
        name = method["name"]
        error = evaluation["metrics"][name].get("error")
        if error:
            raise ValueError(f"Cannot submit {name}: {error}")
    output = result_path.parent
    (output / "release.json").write_text(
        json.dumps(
            dict(
                version=manifest["version"],
                files=manifest["files"],
                submission_files={
                    **evaluation["files"],
                    result_path.name: checksum(result_path),
                },
                **bootstrap_settings(manifest),
            ),
            indent=2,
        )
        + "\n"
    )
    print(f"Results written to {output.resolve()}")
    return pd.DataFrame(result_rows(evaluation))
