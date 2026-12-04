"""Convert pre-pairwise Elo configs in memory before validating current settings."""

from copy import deepcopy
from typing import Literal

from pydantic import BaseModel, ConfigDict, create_model
from pydantic_settings import CliSettingsSource

from judgearena.log import get_logger
from judgearena.tasks.registry import get_packaged_task

logger = get_logger(__name__)


class _Elo(BaseModel):
    model_config = ConfigDict(extra="forbid")
    languages: list[str] | None = None
    elo_random_battles: int | None = None
    n_instructions_per_language: int | None = None
    soft_elo: bool = True
    soft_elo_temperature: float = 0.3
    calibrate_temperature: bool = False
    calibration_size: int | None = None
    baseline_model: str | None = None
    n_bootstraps: int = 20
    fit_mode: Literal["joint", "frozen"] = "joint"


def parse_overrides(settings_cls, argv: list[str]) -> dict:
    """Let the settings parser handle old list and boolean flags as before."""
    args = []
    for arg in argv:
        flag, sep, value = arg.partition("=")
        if flag == "--generation.n_instructions":
            logger.warning("%s is deprecated. Use --run.sampling.limit.", flag)
            arg = "--run.sampling.limit" + sep + value
        args.append(arg)
    if any(
        arg.partition("=")[0] == "--elo" or arg.startswith("--elo.") for arg in args
    ):
        settings_cls = create_model(
            "LegacyCLI", __base__=settings_cls, elo=(_Elo | None, None)
        )
    return CliSettingsSource(settings_cls, cli_parse_args=args)()


def _dataset(dataset: dict, arena: str | None) -> None:
    release = dataset.pop("format", None) or arena
    if arena and release != arena and arena != "LMArena":
        raise ValueError(f"Dataset format {release} conflicts with {arena}.")
    if dataset.pop("battle_columns", None) or release == "battles":
        raise ValueError("Custom battle columns require a dataset adapter.")
    if dataset.get("adapter") == "arena_battles":
        if release == "ComparIA":
            dataset["adapter"] = "comparia"
        elif release and release.startswith("LMArena"):
            dataset["adapter"] = "lmarena"
            if release != "LMArena":
                repo = "lmarena-ai/arena-human-preference-" + release.removeprefix(
                    "LMArena-"
                )
                sources = {
                    k: v
                    for k, v in dataset.get("sources", {}).items()
                    if v.get("repo_id") == repo
                }
                if not sources:
                    raise ValueError(f"No pinned dataset source matches {release}.")
                dataset["sources"] = sources
        else:
            raise ValueError("Specify dataset.adapter: lmarena or comparia.")
        logger.warning(
            "arena_battles is deprecated. Use dataset.adapter: %s.", dataset["adapter"]
        )


def migrate(data: dict, cli_elo: dict | None = None) -> None:
    """Translate the file and its Elo overrides together, before modern CLI overrides."""
    limit = (data.get("generation") or {}).pop("n_instructions", None)
    if limit is not None:
        logger.warning(
            "generation.n_instructions is deprecated. Use run.sampling.limit."
        )
        data.setdefault("run", {}).setdefault("sampling", {}).setdefault("limit", limit)

    spec = (data.get("resolved_task") or {}).get("spec", {})
    saved = spec.get("protocol", {})
    protocol = data.get("protocol") or {}
    old_runner = saved.get("runner") == "elo" or protocol.get("runner") == "elo"
    options = data.pop("elo", None)
    if not old_runner and options is None and cli_elo is None:
        return
    elo = _Elo.model_validate({**(options or {}), **(cli_elo or {})})
    arena = protocol.get("arena") or saved.get("arena")
    for dataset in (spec.get("dataset"), data.get("dataset")):
        if dataset:
            _dataset(dataset, arena)
    run = data.setdefault("run", {})
    if cli_elo and "languages" in cli_elo:
        (run.get("filters") or {}).pop("lang", None)
    if elo.languages:
        from judgearena.datasets import resolve_dataset_filters

        run["filters"] = resolve_dataset_filters(
            None, run.get("filters", {}), {"lang": elo.languages}
        )
    sampling = run.setdefault("sampling", {})
    if elo.elo_random_battles is not None:
        if limit is not None or elo.n_instructions_per_language is not None:
            raise ValueError(
                "Choose random sampling or instruction caps in run.sampling."
            )
        sampling.update(method="random", limit=elo.elo_random_battles)
    if elo.n_instructions_per_language is not None:
        sampling.update(group_by="lang", per_group=elo.n_instructions_per_language)

    if old_runner:
        logger.warning(
            "runner: elo is deprecated. Use runner: pairwise with baseline.strategy: recorded_opponents."
        )
    if not saved:
        task = get_packaged_task(data.get("task", ""))
        saved = task.spec.protocol.model_dump(mode="json") if task else {}
    from judgearena.config import _merge_overrides

    if old_runner and saved.get("runner") == "pairwise":
        protocol = {**protocol, "runner": "pairwise"}
    protocol = _merge_overrides(deepcopy(saved), protocol)
    if protocol.get("runner") not in ("elo", "pairwise"):
        raise ValueError("Elo options require a pairwise task.")
    if old_runner:
        protocol.update(runner="pairwise", baseline={"strategy": "recorded_opponents"})
        protocol.pop("arena", None)
    scoring = protocol.get("scoring", {})
    metrics = [m for m in scoring.get("metrics", []) if m["metric"] == "bradley_terry"]
    if len(metrics) != 1:
        raise ValueError(
            "Set Elo options directly on the intended protocol.scoring.metrics entry."
        )
    params = metrics[0].setdefault("parameters", {})
    explicit_metrics = (data.get("protocol") or {}).get("scoring", {}).get("metrics")
    if not spec and explicit_metrics:
        for key in (options or {}).keys() - (cli_elo or {}).keys():
            field = "soft" if key == "soft_elo" else key
            if field in params and params[field] != getattr(elo, key):
                raise ValueError(
                    f"Conflicting elo.{key}; use protocol.scoring.metrics."
                )
    soft = scoring.pop("default_soft", elo.soft_elo)
    temperature = scoring.pop("default_temperature", elo.soft_elo_temperature)
    params.setdefault("soft", soft)
    params.setdefault("n_bootstraps", elo.n_bootstraps)
    # Packaged tasks now default to frozen. Old Elo commands used joint fitting.
    if not spec and not explicit_metrics:
        params["fit_mode"] = "joint"
        if old_runner:
            params["soft"] = soft
    params.setdefault("fit_mode", "joint")
    judge = protocol.setdefault("judge", {})
    if old_runner or "preference_temperature" not in judge:
        judge["preference_temperature"] = temperature
    for key, value in elo.model_dump(exclude_unset=True).items():
        if key == "languages":
            target = "run.filters.lang"
        elif key in ("elo_random_battles", "n_instructions_per_language"):
            target = "run.sampling"
        elif key in (
            "soft_elo_temperature",
            "calibrate_temperature",
            "calibration_size",
        ):
            field = "preference_temperature" if key == "soft_elo_temperature" else key
            judge[field] = value
            target = "protocol.judge." + field
        else:
            params["soft" if key == "soft_elo" else key] = value
            target = "protocol.scoring.metrics"
        if value is not None:
            logger.warning("elo.%s is deprecated. Use %s.", key, target)
    if not params["soft"] and (old_runner or "soft_elo" in elo.model_fields_set):
        judge.update(
            preference_temperature=None,
            calibrate_temperature=False,
            calibration_size=None,
        )
    params.setdefault(
        "reference_min_battles", 500 if params["fit_mode"] == "joint" else 0
    )
    data["protocol"] = protocol
    if spec and old_runner:
        spec["protocol"] = deepcopy(protocol)
