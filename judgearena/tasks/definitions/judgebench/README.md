# JudgeBench

[JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench) supplies two responses from the same model. The judge picks the correct answer. Use `judgebench-gpt` for 350 GPT-4o pairs or `judgebench-claude` for 270 Claude pairs.

```bash
judgearena --task judgebench --judge.model "$JUDGE"
```

By default the judge sees both orders. Each correct vote adds one, each incorrect vote subtracts one, and a tie or missing verdict contributes zero. A positive total earns credit. Accuracy is the fraction of selected pairs that earn credit. The [upstream scorer](https://github.com/ScalerLab/JudgeBench/blob/main/utils/metrics.py) reports the same quantity as a percentage. `num_unparsed` counts individual verdicts.

JudgeArena uses its own correctness prompt. Compare scores across runs using the same prompt and answer order settings.

## References

- Tan et al. (2024). [JudgeBench: A Benchmark for Evaluating LLM-Based Judges](https://arxiv.org/abs/2410.12784).
