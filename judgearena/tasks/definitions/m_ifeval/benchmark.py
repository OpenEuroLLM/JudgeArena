"""Use the pinned M-IFEval harness and retain its per-constraint decisions."""

import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from judgearena.datasets.data import CompletionData
from judgearena.datasets.registry import DatasetAdapter
from judgearena.prompts.parsing import ParsedScore

REVISION = "10b874dbf8c4ca25ed5d876e1d3226e7f3f9d0dc"


def _harness() -> Path:
    root = os.environ.get("M_IFEVAL_ROOT")
    if not root:
        raise ValueError(f"Set M_IFEVAL_ROOT to the M-IFEval checkout at {REVISION}.")
    revision = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=root, text=True
    )
    if revision.strip() != REVISION:
        raise ValueError(f"M-IFEval requires revision {REVISION}.")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root, check=True)
    return Path(root).resolve()


class Instructions(DatasetAdapter):
    def load_data(self) -> CompletionData:
        """Keep heterogeneous rule arguments intact across Parquet round trips."""
        root = _harness()
        rows = []
        for lang in ("en", "es", "fr", "ja"):
            path = root / "data" / f"{lang}_input_data.jsonl"
            for order, line in enumerate(path.read_text().splitlines()):
                rows.append(
                    dict(
                        lang=lang,
                        instruction=json.loads(line)["prompt"],
                        rule=line,
                        source_order=order,
                    )
                )
        return CompletionData(pd.DataFrame(rows))


def check(samples: pd.DataFrame) -> pd.Series:
    """Run strict then loose in source order, with a fresh seed per language."""
    root = _harness()
    python = os.environ.get("M_IFEVAL_PYTHON", sys.executable)
    scores = {}
    for lang, rows in samples.groupby("lang"):
        rows = rows.sort_values("source_order")
        with TemporaryDirectory() as folder:
            tmp = Path(folder)
            (tmp / "rules").write_text("\n".join(rows.rule))
            responses = rows[["instruction", "completion"]].rename(
                columns={"instruction": "prompt", "completion": "response"}
            )
            responses.to_json(tmp / "responses", orient="records", lines=True)
            subprocess.run(
                [
                    python,
                    "-c",
                    "import random, runpy, langdetect; random.seed(42); langdetect.DetectorFactory.seed=42; "
                    "runpy.run_module('evaluation_main', run_name='__main__')",
                    f"--input_data={tmp / 'rules'}",
                    f"--input_response_data={tmp / 'responses'}",
                    f"--output_dir={tmp}",
                ],
                cwd=root,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            results = {}
            for mode in ("strict", "loose"):
                lines = (tmp / f"eval_results_{mode}.jsonl").read_text().splitlines()
                results[mode] = list(map(json.loads, lines))
        for row, strict, loose in zip(
            rows.itertuples(), results["strict"], results["loose"], strict=True
        ):
            if (
                strict["prompt"] != row.instruction
                or loose["prompt"] != row.instruction
            ):
                raise ValueError(
                    f"M-IFEval prompt mismatch for {lang} sample {row.Index}"
                )
            scores[row.Index] = ParsedScore(
                float(strict["follow_all_instructions"]),
                details={
                    "strict": strict["follow_instruction_list"],
                    "loose": loose["follow_instruction_list"],
                },
            )
    return pd.Series(scores).reindex(samples.index)


class Accuracy:
    """Weight prompts equally for prompt accuracy and constraints equally for instruction accuracy."""

    def calculate(self, rows: pd.DataFrame) -> dict[str, float]:
        result = {}
        for mode in ("strict", "loose"):
            flags = [r["details"][mode] for r in rows.parsed]
            result[f"{mode}_prompt_accuracy"] = sum(map(all, flags)) / len(flags)
            result[f"{mode}_instruction_accuracy"] = sum(map(sum, flags)) / sum(
                map(len, flags)
            )
        return result

    @staticmethod
    def render(result: dict) -> str:
        return json.dumps(result)
