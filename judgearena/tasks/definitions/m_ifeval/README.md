# M-IFEval

Set `M_IFEVAL_ROOT` to a clean [M-IFEval checkout](https://github.com/lightblue-tech/M-IFEval/tree/10b874dbf8c4ca25ed5d876e1d3226e7f3f9d0dc) at the linked revision. Set `M_IFEVAL_PYTHON` to the Python executable in your harness environment if it differs from JudgeArena's. Install the harness's scoring dependencies and language resources there, including spaCy's `es_core_news_sm` and `xx_sent_ud_sm` and NLTK's `punkt_tab`. The upstream harness checks for NLTK data on startup.

```sh
judgearena --task m-ifeval-eu --model.name "$MODEL"
```

Use `m-ifeval-fr`, `m-ifeval-es`, `m-ifeval-en` or `m-ifeval-ja` for one language. `m-ifeval-eu` selects English, Spanish and French. The base task includes English IFEval plus Spanish, French and Japanese M-IFEval. It reports strict and loose accuracy per prompt and per constraint, pooled and by language. Scoring uses seed 42 for Python and language detection. A release saves the rules and wrapper. Scoring still requires the pinned harness.
