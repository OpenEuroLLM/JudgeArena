# Versioned leaderboards

A release saves the inputs selected by the task and its scoring settings. For answer evaluation it also fixes the judge and any opposing answers. For meta-evaluation it fixes the labeled battles and evaluates each submitted model as the judge. You can vary the candidate's generation settings, including temperature. Create a new release version when you change the benchmark.

## Create a release

Save this as `leaderboard.yaml` to compare models on the same 100 Arena-Hard prompts. Creation saves the selected instructions and the task's baseline answers.

```yaml
task: arena-hard-v0.1
judge: {model: OpenRouter/google/gemma-4-31b-it}
run: {sampling: {limit: 100}}
protocol:
  scoring:
    metrics: [{metric: pairwise_win_rate}]
leaderboard: {version: arena-hard-v1}
```

```sh
release=releases/arena-hard-v1
collection=leaderboards/arena-hard-v1
judgearena leaderboard create --config leaderboard.yaml --output "$release"
```

## Submit a model

Set `MODEL` to the candidate's provider and model ID. Repeat these commands for each checkpoint.

```sh
result="results/arena-hard-v1/$MODEL"
judgearena leaderboard evaluate --leaderboard "$release" \
  --model.name "$MODEL" --model.temperature 0 --output "$result" --collection "$collection"
```

Omit `--collection` to inspect the result first or when using `--stage generate`. To add a scored result later or retry a failed addition, run

```sh
judgearena leaderboard add --leaderboard "$release" \
  --submission "$result" --collection "$collection"
```

To generate on one machine and judge later, run `evaluate` with `--stage generate`. Keep the generation directory together. You can also reuse a completed submission directory from the same release. A standalone answers file has no release identity. On the judging machine, pass `--answers path/to/generation/answers.parquet` to `evaluate` with the same model name. Candidate sampling and engine settings are only needed when generating answers. Both stages use the [standard inference cache](cache.md).

For a meta-evaluation task such as `meta-eval-comparia`, use its ordinary `meta_eval.top_models` and `meta_eval.battles_per_model` settings at creation. Submit each judge with the same `--model.name` command above. No candidate answer generation is needed.

## Read results

```sh
judgearena leaderboard table --leaderboard "$release" --collection "$collection" --overall
```

Use `--columns` to choose metric fields and `--sort-by` to order the rows. If the metric was configured with `breakdown_by: [lang]`, use `--breakdown lang` for per-language scores. For frozen Elo, the table shows the opponent ratings the evaluator used to score each submission. A new release has no scores until you add a result. Keep the submission directory to inspect its annotations and metrics. Adding the same result twice produces one collection entry.

## Other release configurations

- [Independent criteria scores](../configs/leaderboard/arena-hard-quality-v1.yaml). The judge scores each answer against a saved rubric. The table can display the overall score and individual fields such as `criteria.clarity.score`.
- [Multilingual battle panel](../configs/leaderboard/lmarena-140k-v1.yaml). The example selects up to 100 battles per language with `run.sampling` and saves the reference battles used for the pooled rating. To also report per-language ratings, set `breakdown_by: [lang]` on the rating metric. Every submission faces the same saved opponents. The rating metric uses the dataset’s `reference_pref` by default. To judge the reference pool at creation, set `protocol.judge.annotate_references: true`. To fit a rating from those judgments or an existing `pref` column, set that metric’s `parameters.reference_pref_col: pref`. Use `leaderboard.max_reference_comparisons` to cap the reference pool independently of the submission panel.

For an annotated battle panel, `reference_battles.parquet` keeps one row per original pair with both `reference_pref` and `pref`. The latter averages valid judge preferences across the requested answer orders and turns. `outcomes.parquet` retains the individual judgments. To reuse these judgments in a new release, pass the original release directory to `create --panel-dir` and disable reference annotation. The next evaluation scores the saved pairs with the new release’s metrics.

With `fit_mode: frozen`, each evaluation fits the opponent ratings from the same saved reference battles and scoring settings. It then holds those ratings fixed while fitting the submitted model. With `fit_mode: joint`, the metric fits each submission together with its reference comparisons. Adding either result leaves earlier entries intact. For frozen Elo and Soft-Elo, candidate intervals are conditional on the reference ratings. Each metric’s `parameters.bootstrap_group` selects the rows to resample together (default `question_id`). The release freezes that choice, `n_bootstraps` and `run.seed`.
