# MT-Bench human judgments

Both tasks use the [human split](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) and judge only the reply at the voted turn. The second turn includes each model's own first reply. Use the original `mt-bench` task for the FastChat comparison against GPT-3.5 Turbo.

```sh
judgearena --task meta-eval-mt-bench --judge.model "$JUDGE"
judgearena --task elo-mt-bench --model.name "$MODEL" --judge.model "$JUDGE"
```

Meta-eval samples at least 50 votes per model across all six models. Each expert vote counts separately. Override the quota with `--run.sampling.battles_per_model`.

Elo fits the six reference ratings from human votes and judges the candidate against one recorded opponent per selected battle. The full run shares 160 question–turn inputs across 3,346 comparisons. Nine votes have a blank reply and are excluded from Elo. Use `--run.sampling.limit 100` to limit candidate comparisons.

## Evaluation protocol

The judge task uses [FastChat](https://github.com/lm-sys/FastChat/tree/main/fastchat/llm_judge) pairwise prompts for one or two turns, both answer orders, temperature 0 and a 2,048-token output limit. The human split supplies no reference solutions, so all categories use the reference-free prompts.

[Table 5](https://arxiv.org/pdf/2306.05685#page=8) reports agreement with and without ties. JudgeArena averages the two votes per pair. Opposite winners yield a tie, while a win and a tie favor the winner. `no_human_ties` excludes human ties only. The paper's S2 excludes ties on either side. The sampling quota, ranking metrics and frozen candidate Elo are JudgeArena settings.

## References

LMSYS released the human judgments under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Zheng et al. (2023). [Judging LLM-as-a-Judge with MT-Bench and Chatbot Arena](https://arxiv.org/abs/2306.05685).
