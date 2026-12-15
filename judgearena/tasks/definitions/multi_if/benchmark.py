"""Evaluate saved conversations with Multi-IF's official per-turn checks."""

import json
import os
import subprocess
import sys

import pandas as pd
from huggingface_hub import hf_hub_download

from judgearena.constants import VLLM_REASONING_START_STR
from judgearena.datasets.data import CompletionData
from judgearena.datasets.registry import DatasetAdapter
from judgearena.prompts.parsing import ParsedScore
from judgearena.tasks.definitions.m_ifeval.benchmark import Accuracy
from judgearena.utils.text import strip_thinking_tags

REVISION = "1cdb53ed18499ad729e0766e5d3099dd5344406f"
LANG = dict(
    English="en",
    French="fr",
    Spanish="es",
    Italian="it",
    Portuguese="pt",
    Russian="ru",
    Hindi="hi",
    Chinese="zh",
)


class Conversations(DatasetAdapter):
    def _csv(self) -> str:
        source = self.task.spec.dataset.sources["conversations"]
        return hf_hub_download(
            source.repo_id,
            source.allow_patterns[0],
            revision=source.revision,
            repo_type="dataset",
        )

    def download(self) -> None:
        self._csv()

    def load_data(self) -> CompletionData:
        """Preserve each conversation and its turn-specific constraints as one row."""
        rows = []
        for row in pd.read_csv(self._csv(), keep_default_na=False).to_dict("records"):
            turns, rules = [], []
            for i in range(1, 4):
                prefix = f"turn_{i}_"
                prompt = row[prefix + "prompt"]
                if i == 3 and not prompt:
                    break
                turns.append(json.loads(prompt)["content"])
                rules.append(
                    dict(
                        instruction_id_list=json.loads(
                            row[prefix + "instruction_id_list"]
                        ),
                        kwargs=list(
                            map(json.loads, json.loads(row[prefix + "kwargs"]))
                        ),
                    )
                )
            lang = LANG[row["language"]]
            rows.append(
                dict(
                    instruction_index=row["key"],
                    lang=lang,
                    instruction=turns[0],
                    user_turns=turns,
                    rules=json.dumps(rules),
                )
            )
        return CompletionData(pd.DataFrame(rows).set_index("instruction_index"))


# Upstream imports local modules and uses global random state. Isolate both from the runner.
_CHECKS = """
import json, random, sys
output, sys.stdout = sys.stdout, sys.stderr
from langdetect import DetectorFactory
from metrics import gen_acc_strict, gen_acc_loose
DetectorFactory.seed = 42
for key, turns in json.load(sys.stdin):
    random.seed(42)
    try:
        print(json.dumps([{
            "strict": gen_acc_strict(t)["follow_instruction_list"],
            "loose": gen_acc_loose(t)["follow_instruction_list"],
        } for t in turns]), file=output)
    except Exception as exc:
        raise ValueError(f"Multi-IF check failed for {key}") from exc
"""


def _final_answer(response: str) -> str:
    """Ignore reasoning for scoring, including a block cut off by the token limit."""
    answer = strip_thinking_tags(response)
    start = answer.lower().find(VLLM_REASONING_START_STR)
    return answer if start == -1 else answer[:start]


def check(samples: pd.DataFrame) -> pd.Series:
    """Match each assistant message with the rules for that user turn."""
    inputs = []
    for row in samples.itertuples():
        if [m["content"] for m in row.messages if m["role"] == "user"] != list(
            row.user_turns
        ):
            raise ValueError(f"Multi-IF prompt mismatch for {row.Index}")
        answers = [m["content"] for m in row.messages if m["role"] == "assistant"]
        rules = json.loads(row.rules)
        if len(answers) != len(rules) or any(not isinstance(a, str) for a in answers):
            raise ValueError(f"Incomplete Multi-IF answers for {row.Index}")
        inputs.append(
            (
                row.Index,
                [
                    dict(rule, response=_final_answer(a))
                    for rule, a in zip(rules, answers, strict=True)
                ],
            )
        )

    root = os.environ.get("MULTI_IF_ROOT")
    if (
        not root
        or subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=root, text=True
        ).strip()
        != REVISION
    ):
        raise ValueError(f"Set MULTI_IF_ROOT to the Multi-IF checkout at {REVISION}")
    subprocess.run(["git", "diff", "--quiet", "HEAD"], cwd=root, check=True)
    output = subprocess.check_output(
        [os.environ.get("MULTI_IF_PYTHON", sys.executable), "-c", _CHECKS],
        input=json.dumps(inputs),
        cwd=root,
        text=True,
    )
    return pd.Series(
        [
            ParsedScore(float(all(turns[-1]["strict"])), details={"turns": turns})
            for turns in map(json.loads, output.splitlines())
        ],
        index=samples.index,
    )


class TurnAccuracy(Accuracy):
    def calculate(self, rows: pd.DataFrame) -> dict:
        """Use only conversations reaching each turn in that turn's denominator."""
        turns = [r["details"]["turns"] for r in rows.parsed]
        result = {}
        for i in range(max(map(len, turns))):
            parsed = [{"details": t[i]} for t in turns if len(t) > i]
            scores = super().calculate(pd.DataFrame({"parsed": parsed}))
            result[f"turn_{i + 1}"] = dict(
                prompts=len(parsed),
                overall=sum(scores.values()) / len(scores),
                **scores,
            )
        return result
