"""Turn-level human votes from Danish Foundation Models' AI Arenaen."""

import pandas as pd

from judgearena.datasets._arena import declared_source_files, voted_turn
from judgearena.datasets.data import PreferenceData, normalize_preferences
from judgearena.datasets.registry import DatasetAdapter
from judgearena.log import get_logger

logger = get_logger(__name__)


class AIArenaenAdapter(DatasetAdapter):
    def download(self) -> None:
        declared_source_files(self.task)

    def load_data(self) -> PreferenceData:
        """Replay the same user turns on both sides, retaining each model's own replies."""
        frame = pd.read_parquet(
            declared_source_files(self.task),
            columns=[
                "response_id",
                "comparison_id",
                "turn",
                "choice",
                "model_a",
                "model_b",
                "full_conversation_a",
                "full_conversation_b",
                "metadata",
            ],
        )
        rated = frame.loc[frame.choice.notna() & frame.choice.ne("idk")]
        rows = []
        for row in rated.itertuples():
            turn = row.turn + 1
            try:
                fields = voted_turn(
                    row.full_conversation_a,
                    row.full_conversation_b,
                    turn,
                    model_a=row.model_a,
                    model_b=row.model_b,
                )
            except ValueError:
                continue
            languages = row.metadata["languages"]
            rows.append(
                dict(
                    question_id=row.response_id,
                    instruction_id=f"ai-arenaen:{row.response_id}",
                    battle_id=row.response_id,
                    session=row.comparison_id,
                    turn=turn,
                    lang=",".join(sorted(languages)) if languages is not None else "",
                    **fields,
                    winner=row.choice,
                    source="human",
                )
            )
        if len(rows) < len(rated):
            logger.warning(
                "Skipped %d incomplete or mismatched AI Arenaen turns.",
                len(rated) - len(rows),
            )
        if not rows:
            raise ValueError("No comparable AI Arenaen votes remain.")
        return PreferenceData.from_battles(
            normalize_preferences(
                pd.DataFrame(rows), self.task.spec.dataset.outcome_preferences
            )
        )
