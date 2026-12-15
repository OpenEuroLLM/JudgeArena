# HelpSteer3

[HelpSteer3 Preference](https://huggingface.co/datasets/nvidia/HelpSteer3) contains 2,017 pairs. The judge sees the conversation and both final responses in both orders. Negative votes favor the first response, positive votes favor the second, and zero means a tie. The agreement metric uses the direction of the vote. The original strength remains in `overall_preference`.

```bash
judgearena --task helpsteer3 --judge.model "$JUDGE" --run.filters '{"domain":["multilingual"]}'
```

Use `--run.filters '{"lang":["french","german"]}'` to select languages. Code prompts are in English. Their programming language is stored separately.

JudgeArena uses the preference validation split. It scores the final response and shows earlier turns as context.

## References

- Wang et al. (2025). [HelpSteer3-Preference](https://arxiv.org/abs/2505.11475) and [HelpSteer3](https://arxiv.org/abs/2503.04378).
