# M-RewardBench

Compare a judge with [M-RewardBench](https://huggingface.co/datasets/CohereLabsCommunity/multilingual-reward-bench) preferences on the same questions in English and 23 translated splits. Simplified and Traditional Chinese have separate scores. The separate translation task is excluded.

```sh
judgearena --task m-rewardbench --judge.model "$JUDGE" --run.sampling.limit 10
```

The limit counts questions. Ten questions across 24 variants give 240 judge inputs by default. Omit the limit for all 2,869 questions. Use `--run.filters '{"lang":["de","fr"]}'` to select languages.

## Evaluation protocol

The prompt adapts [Appendix C, Figure 6](https://arxiv.org/pdf/2410.15522#page=14). The judge sees the language code and chooses A or B. Like the [generative evaluation script](https://github.com/Cohere-Labs-Community/m-rewardbench/blob/main/scripts/run_generative.py), the task presents one order per pair. JudgeArena uses a deterministic shuffle shared across translations. Set `--judge.swap_mode both` to average both orders.

The paper weights subsets and sections. JudgeArena reports agreement per example, pooled and by language. Ties and missing votes earn zero in `accuracy_attempted`. The upstream script awards half credit for an unrecognized verdict.

## Consistency across languages

The paper reports Cohen’s κ against English in Figure 2. JudgeArena reports κ for each language on matched decisions, oriented toward the dataset's preferred answer. It also reports raw agreement, reversals and accuracy differences. κ is undefined when both sets of decisions contain the same single class.

The task compares each translation with English on the same questions. Include English in the language filter, for example `--run.filters '{"lang":["en","de","fr"]}'`. Change `reference_language` in the metric parameters to compare against another language.

`matched_coverage` is the share of selected examples in that language with complete judgments on both sides. Two ties agree. Only a switch between opposing winners counts as a reversal. `accuracy_delta` is translated accuracy minus reference-language accuracy on those matched examples. A value of −0.03 means three percentage points lower.

## References

M-RewardBench uses [ODC-By 1.0](https://opendatacommons.org/licenses/by/1-0/).

- Gureja et al. (2025). [M-RewardBench: Evaluating Reward Models in Multilingual Settings](https://arxiv.org/abs/2410.15522).
