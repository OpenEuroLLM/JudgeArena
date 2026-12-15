"""WildBench's graded reward and optional character-length penalty."""

from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from judgearena.battles import focal_battles, preference_values

EMPTY_ANSWER = "[This model response is empty.]"
TRUNCATED = "... (truncated)"
TASK_TAGS = {
    "Creative Tasks": (
        0.5,
        {"Creative Writing", "Editing", "Brainstorming", "Role playing", "Others"},
    ),
    "Planning & Reasoning": (1.25, {"Planning", "Reasoning"}),
    "Math & Data Analysis": (1, {"Math", "Data Analysis"}),
    "Information/Advice seeking": (0.75, {"Information seeking", "Advice seeking"}),
    "Coding & Debugging": (1.25, {"Coding & Debugging"}),
}


def shorten(text: str) -> str:
    words = text.split(" ", 1000)
    return " ".join(words[:1000]) + TRUNCATED if len(words) > 1000 else text


def excluded_answers(answers: pd.Series) -> pd.Series:
    text = answers.map(shorten).str.strip()
    return text.eq("") | text.str.endswith(TRUNCATED)


def task_scores(frame: pd.DataFrame, scores: pd.Series) -> dict[str, float]:
    """Each example counts once in every matching task group."""
    if "primary_tag" not in frame:
        return {}
    secondary = frame.get("secondary_tags", [()] * len(frame))
    tags = [
        {primary, *extra}
        for primary, extra in zip(frame.primary_tag, secondary, strict=True)
    ]
    result = {}
    for task, (_, members) in TASK_TAGS.items():
        values = scores.loc[[bool(row & members) for row in tags]].dropna()
        if len(values):
            result[task] = float(values.mean())
    return result


def task_macro(scores: dict[str, float]) -> float | None:
    if not scores:
        return None
    total_weight = sum(weight for weight, _ in TASK_TAGS.values())
    return (
        sum(value * TASK_TAGS[name][0] for name, value in scores.items()) / total_weight
    )


@dataclass(frozen=True, kw_only=True)
class WildBenchRewardMetric:
    """Mean reward on [-100, 100]; negative thresholds disable the length penalty."""

    length_penalty_threshold: int = -1

    def __post_init__(self):
        if type(self.length_penalty_threshold) is not int:
            raise ValueError("length_penalty_threshold must be an integer.")

    def calculate(self, battles: pd.DataFrame) -> dict[str, object]:
        frame = focal_battles(battles)
        preferences = preference_values(frame["pref"])
        if not preferences.dropna().isin([0, 0.25, 0.5, 0.75, 1]).all():
            raise ValueError("WildBench reward requires five-level graded preferences.")
        penalized = pd.Series(False, index=frame.index)
        excluded = pd.Series(False, index=frame.index)
        for column in ("completion_model", "completion_baseline"):
            if column in frame:
                answers = frame[column]
                excluded |= excluded_answers(answers) | answers.str.strip().eq(
                    EMPTY_ANSWER
                )
        if self.length_penalty_threshold >= 0:
            difference = (
                frame.completion_model.str.strip().str.len()
                - frame.completion_baseline.str.strip().str.len()
            )
            penalized = (
                preferences.eq(0.25) & difference.gt(self.length_penalty_threshold)
            ) | (preferences.eq(0.75) & difference.lt(-self.length_penalty_threshold))
        # Apply the penalty per judgment, before averaging answer orders.
        rewards = 100 * (1 - 2 * preferences.mask(penalized, 0.5))
        # Upstream counts excluded responses in the overall denominator only.
        rewards = rewards.mask(excluded)
        groups = task_scores(frame, rewards)
        return {
            "reward": float(rewards.sum() / preferences.count())
            if preferences.count()
            else None,
            "task_macro_reward": task_macro(groups),
            "task_rewards": groups,
            "num_excluded": int(excluded.sum()),
            "num_judgments": len(preferences),
            "num_missing": int(preferences.isna().sum()),
            "num_penalized": int((penalized & ~excluded).sum()),
            "length_penalty_threshold": self.length_penalty_threshold,
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        reward = result["reward"]
        value = "unavailable" if reward is None else f"{reward:.2f}"
        return (
            f"WB-Reward: {value} (scale -100 to 100; {result['num_missing']} missing)"
        )


class WildBenchRewardMixMetric(WildBenchRewardMetric):
    """Equal mean of per-reference rewards, counting absent references as zero."""

    def calculate(
        self, battles: pd.DataFrame, *, references: Sequence[str]
    ) -> dict[str, object]:
        frame = (
            battles.dropna(subset=["evaluation_model"])
            if "evaluation_model" in battles
            else battles
        )
        baselines = focal_battles(frame)["baseline"]
        results = {}
        for reference in references:
            results[reference] = super().calculate(frame.loc[baselines == reference])

        def average(key: str) -> float | None:
            values = [result[key] for result in results.values()]
            return sum(value or 0 for value in values) / len(values) if values else None

        tasks = pd.DataFrame([result["task_rewards"] for result in results.values()])
        return {
            "reward": average("reward"),
            "task_rewards": tasks.fillna(0).mean().to_dict(),
            "task_macro_reward": average("task_macro_reward"),
            "references": results,
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        reward = result["reward"]
        value = "unavailable" if reward is None else f"{reward:.2f}"
        return f"WB-Reward-Mix: {value} (scale -100 to 100)"


@dataclass(frozen=True, kw_only=True)
class WildBenchScoreMetric:
    """Average independent scores, on the published WB-Score scale."""

    def calculate(self, annotations: pd.DataFrame) -> dict[str, object]:
        scores = pd.to_numeric(annotations["score"], errors="raise")
        if not scores.dropna().between(1, 10).all():
            raise ValueError("WildBench scores must be between 1 and 10.")
        mean = float(scores.mean()) if scores.notna().any() else None
        adjusted = (scores - 5) * 20
        if "completion" in annotations:
            adjusted = adjusted.mask(excluded_answers(annotations.completion))
        groups = task_scores(annotations, adjusted)
        return {
            "task_macro_score": task_macro(groups),
            "task_scores": groups,
            "raw_mean": mean,
            "score": None if mean is None else (mean - 5) * 20,
            "num_samples": len(scores),
            "num_missing": int(scores.isna().sum()),
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        return f"WB-Score: {result['score']} ({result['num_missing']} missing)"
