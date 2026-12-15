# M-RewardBench

Compare a judge with [M-RewardBench](https://huggingface.co/datasets/CohereLabsCommunity/multilingual-reward-bench) preferences on the same questions in English and 23 translated splits. Simplified and Traditional Chinese have separate scores. The separate translation task is excluded.

```sh
judgearena --task m-rewardbench --judge.model "$JUDGE" --run.sampling.limit 10
```

The limit counts questions. Ten questions across 24 variants in both answer orders give 480 judge inputs. Omit the limit for all 2,869 questions. Use `--run.filters '{"lang":["de","fr"]}'` to select languages.

The report gives overall and per-language agreement with the preferred answer. It counts a tie as a miss and reports coverage separately.

## Consistency across languages

JudgeArena adds the following consistency measures to preference accuracy. They describe whether a judge changes its decision across translations.

The task compares each translation with English on the same questions. Include English in the language filter, for example `--run.filters '{"lang":["en","de","fr"]}'`. Change `reference_language` in the metric parameters to compare against another language.

`matched_coverage` is the share of selected examples in that language with complete judgments on both sides. The metric averages both answer orders before comparing decisions. Two ties agree. Only a switch between opposing winners counts as a reversal. `accuracy_delta` is translated accuracy minus reference-language accuracy on those matched examples. A value of −0.03 means three percentage points lower.

## References

- Gureja et al. (2025). [M-RewardBench: Evaluating Reward Models in Multilingual Settings](https://arxiv.org/abs/2410.15522).
