# MT-Bench human judgments

Both tasks use the [human split](https://huggingface.co/datasets/lmsys/mt_bench_human_judgments) and judge only the reply at the voted turn. The second turn includes each model's own first reply. Use the original `mt-bench` task for the FastChat comparison against GPT-3.5 Turbo.

```sh
judgearena --task meta-eval-mt-bench --judge.model "$JUDGE"
judgearena --task elo-mt-bench --model.name "$MODEL" --judge.model "$JUDGE"
```

Meta-eval samples at least 50 votes per model across all six models. Each expert vote counts separately. Override the quota with `--run.sampling.battles_per_model`.

Elo fits the six reference ratings from human votes and judges the candidate against one recorded opponent per selected battle. The full run shares 160 question–turn inputs across 3,346 comparisons. Nine votes have a blank reply and are excluded from Elo. Use `--run.sampling.limit 100` to limit candidate comparisons.
