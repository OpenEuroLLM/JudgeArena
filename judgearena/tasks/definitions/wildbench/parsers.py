"""WildBench reward labels and absolute scores."""

from __future__ import annotations

import json
import re

from judgearena.prompts.parsing import (
    JudgeParser,
    ParsedPreference,
    ParsedScore,
    ScoreParser,
    _numeric_score,
)


def _verdict(text: str, field: str) -> dict:
    """Upstream accepts the first quoted verdict when JSON decoding fails."""
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        match = re.search(rf'"{field}"\s*:\s*"([^"]*)"', text)
        return {field: match[1]} if match else {}
    return value if isinstance(value, dict) else {}


class WildBenchScore(ScoreParser):
    def parse_result(
        self, judge_completion: str, *, top_logprobs=None
    ) -> ParsedScore | None:
        details = _verdict(judge_completion, "score")
        score = _numeric_score(details.get("score"), self.score_range)
        return ParsedScore(score=score, details=details) if score is not None else None


class WildBenchVerdict(JudgeParser):
    """Parse WildBench's JSON choice, including its quoted-field fallback."""

    name = "wildbench-reward"
    _PREFERENCES = {"A++": 0.0, "A+": 0.25, "A=B": 0.5, "B+": 0.75, "B++": 1.0}

    def parse_result(
        self, judge_completion: str, *, top_logprobs: dict[str, float] | None = None
    ) -> ParsedPreference | None:
        details = _verdict(judge_completion, "choice")
        label = details.get("choice")
        if not isinstance(label, str) or label not in self._PREFERENCES:
            return None
        return ParsedPreference(self._PREFERENCES[label], label=label, details=details)


REWARD = WildBenchVerdict()
SCORE = WildBenchScore("wildbench-score", (1, 10))
