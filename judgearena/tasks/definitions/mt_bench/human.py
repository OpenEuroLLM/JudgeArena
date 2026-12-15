"""Human votes on pairs of recorded MT-Bench conversations."""

import pandas as pd

from judgearena.datasets._arena import declared_source_files, voted_turn
from judgearena.datasets.data import PreferenceData, normalize_preferences
from judgearena.datasets.registry import DatasetAdapter


class MTBenchHumanAdapter(DatasetAdapter):
    def download(self) -> None:
        declared_source_files(self.task)

    def load_data(self) -> PreferenceData:
        """Share candidate inputs by question and turn while retaining every vote."""
        votes = pd.read_parquet(declared_source_files(self.task))
        rows = []
        for vote in votes.itertuples():
            rows.append(
                dict(
                    question_id=vote.question_id,
                    instruction_id=f"mt-bench:{vote.question_id}:{vote.turn}",
                    winner=vote.winner,
                    annotator=vote.judge,
                    lang="en",
                    source="human",
                    turn=vote.turn,
                    **voted_turn(
                        vote.conversation_a,
                        vote.conversation_b,
                        vote.turn,
                        model_a=vote.model_a,
                        model_b=vote.model_b,
                    ),
                )
            )
        battles = pd.DataFrame(rows)
        battles["instruction_index"] = pd.factorize(battles.instruction_id)[0]
        return PreferenceData.from_battles(
            normalize_preferences(battles, self.task.spec.dataset.outcome_preferences)
        )
