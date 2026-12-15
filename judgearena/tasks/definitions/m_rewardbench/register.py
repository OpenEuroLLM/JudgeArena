from judgearena.datasets.registry import register_dataset
from judgearena.tasks.definitions.m_rewardbench.dataset import MRewardBenchAdapter

register_dataset("m_rewardbench")(MRewardBenchAdapter)
