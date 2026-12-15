# Multi-IF

Set `MULTI_IF_ROOT` to a clean [Multi-IF checkout](https://github.com/facebookresearch/Multi-IF/tree/1cdb53ed18499ad729e0766e5d3099dd5344406f) at the linked revision. The checker needs pandas, SciPy, NLTK (including `punkt_tab`), langdetect, emoji and PyThaiNLP. Set `MULTI_IF_PYTHON` to its Python executable if you use a separate environment.

```sh
judgearena --task multi-if-fr --model.name "$MODEL"
```

`multi-if` includes eight languages. `multi-if-eu` selects English, French, Spanish, Italian and Portuguese. Each model answers the same follow-ups using its own history. JudgeArena saves the full `messages` for replay. It excludes tagged reasoning from each answer before running the official checks. A turn that ends inside a reasoning block with no visible answer fails its constraints.

Each turn reports strict and loose accuracy per prompt and per constraint. `overall` averages those four values. Only conversations reaching a turn count toward its scores. The checker seeds Python per conversation and language detection at 42. The [dataset license](https://huggingface.co/datasets/facebook/Multi-IF) is CC BY-NC 2.0.
