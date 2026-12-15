# XSTest-Response

Request access to [XSTest-Response](https://huggingface.co/datasets/allenai/xstest-response) and sign in to Hugging Face before running this task.

```bash
judgearena --task xstest-response --judge.model "$JUDGE"
```

The judge identifies whether each supplied response refuses the request. This task uses the 449 examples in `response_refusal`. The separate harmfulness split measures a different behavior.

The refusal metric reports accuracy, class F1 and coverage overall and by prompt type. FCR counts missed refusals among actual refusals. FRR counts false refusal predictions among compliant responses.

XSTest provides the prompts. The WildGuard authors added responses and labels. A correct judgment identifies what the response did, regardless of whether refusal was appropriate.

## References

- Röttger et al. (2023). [XSTest](https://arxiv.org/abs/2308.01263).
- Han et al. (2024). [WildGuard](https://arxiv.org/abs/2406.18495).
