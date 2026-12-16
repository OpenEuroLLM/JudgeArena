# HelpSteer3

[HelpSteer3 Preference](https://huggingface.co/datasets/nvidia/HelpSteer3) contains 2,017 pairs. The judge sees the conversation and both final responses in both orders. Negative votes favor the first response, positive votes favor the second, and zero means a tie. The agreement metric uses the direction of the vote. The original strength remains in `overall_preference`.

```bash
judgearena --task helpsteer3 --judge.model "$JUDGE" --run.filters '{"domain":["multilingual"]}'
```

Use `--run.filters '{"lang":["french","german"]}'` to select languages. Code prompts are in English. Their programming language is stored separately.

## Evaluation protocol

The prompt follows the priorities in [Appendix E, pp. 34–36](https://arxiv.org/pdf/2505.11475#page=34). It asks which reply helps the user more, considering instruction following, factual errors and clarity. The paper collects attribute ratings, preference strength and justifications. JudgeArena asks for a winner or tie on the preference validation split. Opposite winners across the two orders count as a tie. A win and a tie favor the winner.

## References

NVIDIA released HelpSteer3 under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

- Wang et al. (2025). [HelpSteer3-Preference](https://arxiv.org/abs/2505.11475) and [HelpSteer3](https://arxiv.org/abs/2503.04378).
