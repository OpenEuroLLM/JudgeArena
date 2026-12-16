from judgearena.benchmarks.scoring import register_metric
from judgearena.datasets.registry import register_dataset
from judgearena.tasks.definitions.helpsteer2.dataset import (
    HelpSteer2Adapter,
)
from judgearena.tasks.definitions.helpsteer2.metrics import HelpfulnessAgreement

register_dataset("helpsteer2")(HelpSteer2Adapter)
register_metric("helpfulness_agreement")(HelpfulnessAgreement)
