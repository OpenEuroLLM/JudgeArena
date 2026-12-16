from judgearena.datasets.registry import register_dataset
from judgearena.tasks.definitions.ai_arenaen.dataset import AIArenaenAdapter

register_dataset("ai_arenaen")(AIArenaenAdapter)
