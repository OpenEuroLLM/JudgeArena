"""PairScore temperature calibration against reference preferences."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from judgearena.battles import has_support
from judgearena.benchmarks.pairwise.judging import judge_comparisons
from judgearena.log import get_logger
from judgearena.prompts.parsing import PairScore, score_preference
from judgearena.prompts.registry import ResolvedJudgePrompt
from judgearena.tasks.schema import PairwiseJudgeSpec

if TYPE_CHECKING:
    from judgearena.cache.inference import PreparedModel
    from judgearena.config import RunConfig

logger = get_logger(__name__)


def apply_pairscore_temperature(
    annotations: pd.DataFrame, *, temperature: float
) -> pd.DataFrame:
    """Recompute canonical preferences without changing the raw judge annotations."""
    preferences = []
    for parsed in annotations["parsed"]:
        scores = {} if parsed is None else parsed["scores"]
        preferences.append(
            score_preference(scores.get("A"), scores.get("B"), temperature=temperature)
        )
    preferences = pd.Series(preferences, index=annotations.index, dtype=float)
    return annotations.assign(
        pref=preferences.where(~annotations["swapped"], 1 - preferences)
    )


def apply_prompt_temperatures(annotations, prompts, *, temperature):
    """Apply a score-to-preference temperature only to PairScore outcomes."""
    presets = {
        prompt.preset_name for prompt in prompts if isinstance(prompt.parser, PairScore)
    }
    selected = annotations["prompt_preset"].isin(presets)
    result = annotations.copy()
    if selected.any():
        result.loc[selected, "pref"] = apply_pairscore_temperature(
            result.loc[selected], temperature=temperature
        )["pref"]
    return result


def fit_temperature(
    delta_s: np.ndarray,
    y: np.ndarray,
    bounds: tuple[float, float] = (-10.0, 10.0),
) -> float:
    """Fit ``T`` in ``P(A>B) = sigmoid(T * (score_A - score_B))``."""
    delta_s = np.asarray(delta_s, dtype=float)
    y = np.asarray(y, dtype=float)
    non_tie = y != 0.5
    delta_s = delta_s[non_tie]
    y = y[non_tie]
    if len(delta_s) == 0:
        raise ValueError(
            "No non-tie observations available for temperature calibration."
        )

    agreement = (2 * y - 1) * delta_s

    def negative_log_likelihood(temperature: float) -> float:
        return float(np.sum(np.logaddexp(0.0, -temperature * agreement)))

    result = minimize_scalar(
        negative_log_likelihood,
        bounds=bounds,
        method="bounded",
    )
    return float(result.x)


def calibrate_pairscore_temperature(
    battles: pd.DataFrame,
    *,
    sample_size: int | None,
    rng: np.random.Generator,
    judge_chat_model,
    swap_mode: str,
    prompt: ResolvedJudgePrompt,
    truncate_input_chars: int | None,
    default_temperature: float | None,
) -> float | None:
    """Sample validated reference comparisons and fit their PairScore temperature."""
    if not isinstance(prompt.parser, PairScore):
        parser_name = getattr(prompt.parser, "name", type(prompt.parser).__name__)
        logger.warning(
            "PairScore temperature calibration does not apply to parser %r; "
            "using its preferences unchanged.",
            parser_name,
        )
        return None

    logger.info("Calibrating PairScore temperature against reference annotations.")
    n_samples = (
        min(sample_size, len(battles)) if sample_size is not None else len(battles)
    )
    sample = battles.sample(
        n=n_samples,
        random_state=int(rng.integers(0, 2**31)),
    )
    if int(sample.reference_pref.isin([0.0, 1.0]).sum()) < 10:
        logger.warning("Fewer than 10 labeled non-ties; keeping default temperature.")
        return None
    judgments = judge_comparisons(
        judge_chat_model,
        sample,
        [(prompt, sample.index)],
        swap_mode="both" if swap_mode == "both" else "fixed",
        strip_thinking_before_judging=False,
        truncate_input_chars=truncate_input_chars,
        use_tqdm=False,
    )
    # Calibration historically fits only the original arena answer order.
    annotations = judgments.loc[judgments["orientation"] != "reversed"]

    score_differences: list[float] = []
    outcomes: list[float] = []
    for parsed, reference_preference in zip(
        annotations["parsed"], sample["reference_pref"], strict=True
    ):
        scores = {} if parsed is None else parsed["scores"]
        score_a = scores.get("A")
        score_b = scores.get("B")
        if score_a is None or score_b is None:
            continue
        if reference_preference not in (0.0, 1.0):
            continue
        score_differences.append(score_a - score_b)
        outcomes.append(1.0 - reference_preference)

    if len(score_differences) < 10:
        logger.warning(
            "Only %d valid calibration pairs (need ≥10); keeping default temperature.",
            len(score_differences),
        )
        return None

    temperature = fit_temperature(
        np.array(score_differences),
        np.array(outcomes),
    )
    logger.info(
        "Calibration pairs: %d  T* = %.4f  (default was %s)",
        len(score_differences),
        temperature,
        default_temperature,
    )
    return temperature


def calibrated_temperature(
    cfg: RunConfig,
    battles: pd.DataFrame,
    prompt: ResolvedJudgePrompt,
    model: PreparedModel,
    *,
    rng: np.random.Generator | None,
    default: float | None,
) -> float | None:
    """Fit the judge's PairScore scale on supported labeled battles.

    Sampling uses the supplied generator or the run seed. Return the supplied
    default when the prompt or the available judgments cannot support a fit.
    """
    spec = cfg.preference_settings
    assert isinstance(spec, PairwiseJudgeSpec)
    labeled = (
        battles.dropna(subset=["reference_pref"])
        if "reference_pref" in battles
        else battles.iloc[:0].assign(reference_pref=None)
    )
    fitted = calibrate_pairscore_temperature(
        labeled.loc[has_support(labeled, spec.calibration_min_battles)],
        sample_size=spec.calibration_size,
        rng=rng if rng is not None else np.random.default_rng(cfg.run.seed),
        judge_chat_model=model,
        swap_mode=cfg.judge.swap_mode,
        prompt=prompt,
        truncate_input_chars=cfg.generation.truncate_judge_input_chars,
        default_temperature=default,
    )
    return default if fitted is None else fitted


def freeze_preference_temperature(
    cfg: RunConfig, battles: pd.DataFrame, *, rng: np.random.Generator | None = None
) -> RunConfig:
    """Return the release config with its preference scale fixed for submissions.

    When calibration is enabled, sample from the supplied reference battles
    using rng or the run seed. An already fixed config is returned as supplied.
    """
    protocol = cfg.resolved_protocol
    assert protocol.runner == "pairwise"
    if not protocol.judge.calibrate_temperature:
        return cfg
    from judgearena.benchmarks.execution import build_judge
    from judgearena.benchmarks.pairwise.judging import prepare_pairwise_judging
    from judgearena.evaluate import resolve_run_judge_prompt

    assert cfg.resolved_task is not None
    prompt = resolve_run_judge_prompt(
        cfg.resolved_task,
        cfg.judge,
        multi_turn=protocol.generation.mode == "multi_turn_chat",
    )
    temperature = cfg.preference_temperature
    if prompt.judging_mode == "pairwise":
        _, judge_temperature = prepare_pairwise_judging(
            cfg, prompt, battles, reference_battles=battles
        )
        temperature = calibrated_temperature(
            cfg,
            battles,
            prompt,
            build_judge(cfg, default_temperature=judge_temperature),
            rng=rng,
            default=temperature,
        )
    values = cfg.model_dump()
    values["protocol"] = protocol.model_dump()
    values["protocol"]["judge"].update(
        calibrate_temperature=False, preference_temperature=temperature
    )
    return type(cfg)(**values)
