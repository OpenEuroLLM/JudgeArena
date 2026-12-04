"""Local release creation and submission commands."""

import argparse
from pathlib import Path

import pandas as pd

from judgearena.config import PreparationConfig, resolve_cli_config
from judgearena.leaderboard.evaluate import evaluate_release
from judgearena.leaderboard.release import prepare_release, require_evaluation_stage
from judgearena.leaderboard.settings import LeaderboardSettings
from judgearena.leaderboard.submissions import add_submission, submission_table
from judgearena.log import configure_logging, get_logger

logger = get_logger(__name__)


class LeaderboardCreateConfig(PreparationConfig):
    """Expose release settings alongside the ordinary run CLI fields."""

    leaderboard: LeaderboardSettings


def run_leaderboard_command(argv: list[str]) -> None:
    """Dispatch a leaderboard subcommand and pass candidate overrides to the run config."""
    parser = argparse.ArgumentParser(prog="judgearena leaderboard", allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    create = commands.add_parser("create", allow_abbrev=False)
    create.add_argument("--config", "--config_path", type=Path)
    create.add_argument(
        "--panel-dir",
        "--candidate",
        type=Path,
        help="Directory containing panel.parquet and reference_battles.parquet for a curated panel.",
    )
    create.add_argument("--output", type=Path, required=True)
    evaluate = commands.add_parser(
        "evaluate",
        allow_abbrev=False,
        epilog="Candidate settings: --model.name, --model.temperature, --model.engine_kwargs, etc. CLI values override the optional config.",
    )
    evaluate.add_argument("--leaderboard", type=Path, required=True)
    evaluate.add_argument("--config", "--config_path", type=Path)
    evaluate.add_argument("--output", type=Path, required=True)
    evaluate.add_argument(
        "--collection", type=Path, help="Add the scored result to this collection."
    )
    evaluate.add_argument("--answers", type=Path)
    evaluate.add_argument("--store-root", type=Path)
    add = commands.add_parser("add", allow_abbrev=False)
    add.add_argument("--leaderboard", type=Path, required=True)
    add.add_argument("--submission", type=Path, required=True)
    add.add_argument("--collection", type=Path, required=True)
    table = commands.add_parser("table", allow_abbrev=False)
    table.add_argument("--leaderboard", type=Path, required=True)
    table.add_argument("--collection", type=Path, required=True)
    table.add_argument("--columns", nargs="+")
    view = table.add_mutually_exclusive_group()
    view.add_argument(
        "--overall", action="store_true", help="Show overall metrics only"
    )
    view.add_argument(
        "--breakdown", metavar="FIELD", help="Show one metric breakdown, e.g. lang"
    )
    table.add_argument("--sort-by")
    table.add_argument("--descending", action="store_true")
    args, overrides = parser.parse_known_args(argv)
    if args.command in ("add", "table"):
        if overrides:
            parser.error(f"Unrecognized arguments: {' '.join(overrides)}")
        if args.command == "add":
            print(add_submission(args.leaderboard, args.submission, args.collection))
        else:
            print(
                submission_table(
                    args.leaderboard,
                    args.collection,
                    columns=args.columns,
                    overall=args.overall,
                    breakdown=args.breakdown,
                    sort_by=args.sort_by,
                    ascending=not args.descending,
                ).to_string(index=False)
            )
        return
    if args.command == "create":
        declaration = resolve_cli_config(
            overrides, config_path=args.config, settings_cls=LeaderboardCreateConfig
        )
        require_evaluation_stage(declaration.get("stage", "evaluate"))
        settings = LeaderboardSettings.model_validate(
            declaration.pop("leaderboard", {})
        )
        cfg = PreparationConfig(**declaration)
        configure_logging(cfg.run.verbosity, log_file=cfg.run.log_file)
        prepare_release(
            cfg,
            settings,
            args.output,
            candidate=args.panel_dir,
        )
        logger.info("Release written to %s", args.output.resolve())
    else:
        declaration = resolve_cli_config(
            overrides, config_path=args.config, allowed_sections={"model", "stage"}
        )
        stage = declaration.get("stage", "evaluate")
        if args.collection is not None and stage == "generate":
            raise ValueError(
                "--collection requires scoring. Omit it for --stage generate."
            )
        configure_logging()
        result = evaluate_release(
            args.leaderboard,
            declaration.get("model", {}),
            args.output,
            answers=args.answers,
            stage=stage,
            store_root=args.store_root,
        )
        print(
            result.to_string(index=False)
            if isinstance(result, pd.DataFrame)
            else result
        )
        if args.collection is not None:
            print(add_submission(args.leaderboard, args.output, args.collection))
