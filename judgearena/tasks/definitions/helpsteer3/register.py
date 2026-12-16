from judgearena.datasets.registry import register_dataset
from judgearena.tasks.definitions.helpsteer3.dataset import (
    HelpSteer3Adapter,
)

register_dataset("helpsteer3")(HelpSteer3Adapter)
