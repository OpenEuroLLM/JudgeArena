from judgearena.benchmarks.scoring import register_metric
from judgearena.datasets.registry import register_dataset
from judgearena.tasks.definitions.m_rewardbench.dataset import MRewardBenchAdapter
from judgearena.tasks.definitions.m_rewardbench.metrics import (
    MultilingualConsistencyMetric,
)

register_dataset("m_rewardbench")(MRewardBenchAdapter)
register_metric("multilingual_consistency")(MultilingualConsistencyMetric)
