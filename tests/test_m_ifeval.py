import pandas as pd

from judgearena.tasks.definitions.m_ifeval.benchmark import Accuracy


def test_instruction_accuracy_weights_constraints():
    rows = pd.DataFrame(
        {
            "parsed": [
                {"details": {"strict": [True], "loose": [True]}},
                {"details": {"strict": [True, False], "loose": [True, True]}},
            ]
        }
    )
    assert Accuracy().calculate(rows) == {
        "strict_prompt_accuracy": 0.5,
        "strict_instruction_accuracy": 2 / 3,
        "loose_prompt_accuracy": 1,
        "loose_instruction_accuracy": 1,
    }
