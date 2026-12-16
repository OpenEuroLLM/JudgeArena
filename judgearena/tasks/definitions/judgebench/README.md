# JudgeBench

[JudgeBench](https://huggingface.co/datasets/ScalerLab/JudgeBench) supplies two responses from the same model. The judge picks the correct answer. Use `judgebench-gpt` for 350 GPT-4o pairs or `judgebench-claude` for 270 Claude pairs.

```bash
judgearena --task judgebench --judge.model "$JUDGE"
```

By default the judge sees both orders. Each correct vote adds one, each incorrect vote subtracts one, and a tie or missing verdict contributes zero. A positive total earns credit. Accuracy is the fraction of selected pairs that earn credit. The [upstream scorer](https://github.com/ScalerLab/JudgeBench/blob/main/utils/metrics.py) reports the same quantity as a percentage. `num_unparsed` counts individual verdicts.

## Evaluation protocol

The task uses the [Arena-Hard judge](https://github.com/ScalerLab/JudgeBench/blob/main/utils/judges.py) with temperature 0 and a 4,096-token output limit per order. The shared Arena-Hard preset supplies the system and user templates. A strong win and a slight win each count as one vote.

Upstream asks for a continuation if the verdict is missing and rejects conflicting labels. JudgeArena makes one request per order, takes the last recognized verdict and accepts a single bracket pair as a fallback. Check `num_unparsed` alongside accuracy.

## References

JudgeBench uses the [MIT License](https://opensource.org/license/mit).

- Tan et al. (2024). [JudgeBench: A Benchmark for Evaluating LLM-Based Judges](https://arxiv.org/abs/2410.12784).
