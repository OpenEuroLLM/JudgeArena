# HelpSteer2

[HelpSteer2](https://huggingface.co/datasets/nvidia/HelpSteer2) compares predicted helpfulness with 1,038 human ratings. It reports mean absolute error, Spearman correlation and coverage. Only integer scores from 0 to 4 count. Correlation is undefined for constant scores.

```bash
judgearena --task helpsteer2 --judge.model "$JUDGE" --run.sampling.limit 10
```
