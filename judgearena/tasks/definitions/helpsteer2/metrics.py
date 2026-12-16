"""Agreement with the human helpfulness score on the 0–4 scale."""

import json

import pandas as pd


class HelpfulnessAgreement:
    required_columns = ("score", "helpfulness")

    def calculate(self, rows: pd.DataFrame) -> dict[str, object]:
        """Exclude invalid scores and report how many responses were scored."""
        scores = pd.to_numeric(rows.score, errors="coerce")
        valid = scores.isin(range(5))
        predicted = scores[valid]
        reference = rows.helpfulness[valid]
        return {
            "n": len(rows),
            "num_valid": len(predicted),
            "coverage": float(valid.mean()) if len(rows) else None,
            "mae": float((predicted - reference).abs().mean())
            if len(predicted)
            else None,
            "spearman": float(predicted.corr(reference, method="spearman"))
            if predicted.nunique() > 1 and reference.nunique() > 1
            else None,
        }

    @staticmethod
    def render(result: dict[str, object]) -> str:
        return json.dumps(result)
