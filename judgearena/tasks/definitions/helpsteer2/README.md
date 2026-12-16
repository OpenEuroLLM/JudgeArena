# HelpSteer2

[HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) compares predicted helpfulness with 1,038 human ratings. It reports mean absolute error, Spearman correlation and coverage. Only integer scores from 0 to 4 count. Correlation is undefined for constant scores.

```bash
judgearena --task helpsteer2 --judge.model "$JUDGE" --run.sampling.limit 10
```

## Evaluation protocol

The [judge prompt](prompts/helpfulness.yaml) adapts the five helpfulness levels in [Appendix G.3.1, pp. 21–22](https://arxiv.org/pdf/2406.08673#page=21). Human annotators saw two responses and rated several attributes. JudgeArena shows one validation response at a time and requests only its helpfulness score. The JSON format and agreement metrics are JudgeArena choices.

## References

NVIDIA released HelpSteer2 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Wang et al. (2024). [HelpSteer2](https://arxiv.org/abs/2406.08673) and [HelpSteer2-Preference](https://arxiv.org/abs/2410.01257).
