# M-RewardBench

Compare a judge with [M-RewardBench](https://huggingface.co/datasets/CohereLabsCommunity/multilingual-reward-bench) preferences on the same questions in English and 23 translated splits. Simplified and Traditional Chinese have separate scores. The separate translation task is excluded.

```sh
judgearena --task m-rewardbench --judge.model "$JUDGE" --run.sampling.limit 10
```

The limit counts questions. Ten questions across 24 variants in both answer orders give 480 judge inputs. Omit the limit for all 2,869 questions. Use `--run.filters '{"lang":["de","fr"]}'` to select languages.

The report gives overall and per-language agreement with the preferred answer. It counts a tie as a miss and reports coverage separately.
