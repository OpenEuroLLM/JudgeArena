# Task definitions

Task YAML defines a benchmark: pinned data, field mappings, baseline policy, judging and metrics. A run config selects models and experiment settings. Publish a new task version when changing benchmark defaults; use [configuration overrides](../../docs/configuration.md) for individual experiments.

## Layout

```text
tasks/
├── definitions/       # Packaged task YAML, grouped by benchmark family
├── schema/            # Typed YAML contracts, separated by responsibility
├── registry.py        # Loading, discovery, task lookup, and validation
└── cli.py             # `judgearena tasks ...` commands
```

Benchmark-specific adapters, metrics, parsers and rendering code live beside their task definitions. Shared dataset components stay in `judgearena/datasets/`, shared execution in `judgearena/benchmarks/`, and shared prompt components in `judgearena/prompts/`. See [prompt bundles](../prompts/README.md).

## Prepare an offline run

```bash
judgearena tasks download mt-bench
judgearena tasks download --config_path run.yaml
```

The config form uses the resolved dataset revision, filters, selected models,
baselines and metrics. It loads available saved answers and prepares external
scoring assets. It does not generate answers or download model weights.

Use the same `JUDGEARENA_DATA` and `HF_HOME` on the download host and compute
node, and bind them into containers. Set `HF_HUB_OFFLINE=1` and
`HF_DATASETS_OFFLINE=1` on offline nodes. Task inputs live under
`$JUDGEARENA_DATA/tables`; revision-specific directories keep downloads separate.
Arena-Hard's scoring tokenizer uses `$JUDGEARENA_DATA/tiktoken-cache` unless
`TIKTOKEN_CACHE_DIR` is set. Response caches use `run.store_root` separately.
Run preparation with this version before moving the job offline.

Custom metrics can implement `prefetch()` to prepare their external assets.
Preparation reports download or metric-construction failures rather than
claiming those assets are ready.

## Add a task using existing components

Create a public YAML file under `definitions/<family>/`. Files beginning with
`_` are private bases and are not runnable tasks.

```yaml
extends: ../alpaca_eval/_base.yaml
task: example-pairwise
description: Score AlpacaEval answers with pairwise win rate.

protocol:
  judge:
    default_prompt_preset: default
  scoring:
    metrics:
      - metric: pairwise_win_rate
```

Reuse a private `_base.yaml` with `extends: _base.yaml` when several versions
share meaningful settings. Avoid inheritance merely to save a few lines.

Validate the result before running it:

```bash
judgearena tasks validate example-pairwise
judgearena tasks show example-pairwise --resolved
```

The resolved view includes inherited values and hashes of every YAML resource.

## Add a dataset adapter

An adapter loads data and returns `CompletionData` or `PreferenceData`.
For example, this adapter reads local Parquet files:

```python
import pandas as pd

from judgearena.datasets.data import CompletionData
from judgearena.datasets.registry import DatasetAdapter, register_dataset


@register_dataset("local_questions")
class LocalQuestions(DatasetAdapter):
    def load_data(self) -> CompletionData:
        questions = pd.read_parquet(self.task.spec.dataset.options["path"])
        return CompletionData.from_frames(
            questions.rename(columns={"id": "instruction_index", "prompt": "instruction"}),
        )
```

Replace the example task's `dataset` section with:

```yaml
dataset:
  adapter: local_questions
  options:
    path: questions.parquet
```

The adapter decides which `sources`, `fields` and `options` it needs.
Pin data revisions when publishing a reproducible benchmark.

Import the adapter before loading a task that uses it. Registration lasts for
that Python process. To run `my_tasks/example/example-pairwise.yaml`:

```python
from pathlib import Path

from judgearena.benchmarks.runner import run_benchmark
from judgearena.config import RunConfig
from judgearena.tasks import load_tasks

task = load_tasks(Path("my_tasks"))["example-pairwise"]
cfg = RunConfig(
    task=task.task,
    resolved_task=task,
    model={"name": "Dummy/candidate", "baseline": "Dummy/baseline"},
    judge={"model": "Dummy/score_A: 8 score_B: 6"},
)
run_benchmark(cfg)
```

Use Python for external adapters and task roots; the CLI loads installed tasks.

### Run without a task YAML

Supply validated data directly, or declare `dataset` with a registered adapter:

```python
import pandas as pd
from judgearena import CompletionData, RunConfig, run_benchmark

data = CompletionData(
    instructions=pd.DataFrame({"instruction": ["Describe the weather."]}),
    model_outputs=pd.DataFrame(
        [(0, "candidate", "It is raining.")],
        columns=["instruction_index", "model", "completion"],
    ),
)
cfg = RunConfig(
    evaluation_name="grammar-example",
    protocol={
        "runner": "single_answer",
        "generation": {"mode": "single_turn_chat"},
        "judge": {"default_prompt_preset": "single-score"},
        "scoring": {"metrics": [{"metric": "mean_score"}]},
    },
    model={"name": "candidate"},
    judge={"model": 'Dummy/{"score": 8}'},
    run={"store_root": None},
)
annotations = run_benchmark(cfg, data=data)
print(annotations[["model", "score"]])
```

The dummy response checks execution, not answer quality. `evaluation_name` names taskless artifacts and caches. Supply the data again when replaying a Python run; see [saved results and replay](../../docs/cache.md#replay-a-run) for config and component snapshots.

### Dataset contracts

| Workflow | Adapter output |
|---|---|
| Text pairwise | `CompletionData`: indexed `instruction` rows; optional outputs with `instruction_index`, `model`, and `completion`. Missing answers are generated. |
| Multi-turn pairwise | `CompletionData` with `user_turns` (a list of user prompts) per instruction. Saved outputs also carry `messages`, a list of role/content dictionaries ending in an assistant answer. |
| Supplied-history generation | `CompletionData` with input `messages` per row; optional `instruction_id` sets cache identity. Each row produces one answer. |
| Anchored Elo | `PreferenceData`: canonical comparisons with observed `reference_pref` values supplying rating anchors. |
| Meta-evaluation | `PreferenceData` with observed `reference_pref` values. Current meta metrics require discrete references (`0`, `0.5`, `1`). Existing battle IDs are preserved; otherwise `PreferenceData` assigns row IDs. Adapters should supply IDs stable across reloads. |

Instruction IDs must be unique and nonmissing; output IDs must match their types.
`PreferenceData` requires `instruction_index`, `instruction`, `model_a`,
`completion_a`, `model_b`, and `completion_b`. Reference labels and provenance
are optional. Adapters map source labels to `reference_pref`: `0` favors A, `1`
favors B, and `0.5` is a tie. New judge results use `pref`. Reference labels belong
to the original answer pair and are not inherited when new comparisons are built.
See [data.py](../datasets/data.py) for the canonical columns and validation.
Meta-eval metrics receive judged outcomes plus unjudged reference rows (`sampled=false`).
Generic win rate ignores missing preferences, but its missing count includes
unjudged rows. Custom metrics can select `rows.loc[rows["sampled"]]` when needed.
Reference metrics combine answer orders per comparison; `minimum_score_by` is
unsupported here because it discards the original reference labels.

`from_battles()` derives outputs from the A/B columns, including `messages_a`
and `messages_b` when supplied. The built-in arena adapter exposes only the first
user/assistant turn as instruction and answer text. Source system prompts stay
in metadata and are not added to the judge input. It logs and excludes malformed
or mismatched source pairs. Multi-turn evaluation needs complete histories.

Output metadata is preserved in judging rows; pairwise rows suffix it with `_a`
or `_b`. Saved output `messages` contain the completed conversation. Independent
judging retains instruction-side `messages` as `input_messages`; other overlapping
metadata names must be renamed in the adapter. Exports JSON-encode nested and
mixed-type columns, including mixed integer/string IDs; use `json.loads` on
those columns to restore original values before joining.

Standard prompt fields `completion` (or `completion_a`/`completion_b`) render
complete conversations when available. Use `completion_text` (or
`completion_a_text`/`completion_b_text`) for the answer text alone, for example
when your template already includes the history. Both respect thinking removal
and truncation settings.

MT-Bench-101 and WildBench adapters handle fixed source formats and reject
`dataset.fields`. For another source layout, normalize it in your own adapter.

Extra columns remain metadata. Use `--run.filters '{"category": ["coding"]}'`
to select any available metadata field. Task variants and runtime filters are
intersected; empty selections raise an error.

## Recorded opponents and Elo

Arena tasks use `runner: pairwise` and `protocol.baseline.strategy: recorded_opponents`. Each sampled battle supplies one opponent answer. With named baselines, sampling selects instructions before pairing each with the selected baselines.

```yaml
task: elo-comparia
run:
  sampling: {group_by: lang, per_group: 100}
  filters: {lang: [en, fr]}
protocol:
  scoring:
    metrics:
      - metric: pairwise_win_rate
      - metric: bradley_terry
        parameters: {fit_mode: frozen, soft: true, n_bootstraps: 20}
```

`per_group` caps battle rows in their existing order; it does not randomly balance
groups. A total `run.sampling.limit` applies afterward and can reduce
group coverage. Omit that total limit to retain each group’s quota. To draw a random sample instead, use `sampling: {method: random, limit: 100}` under `run`.

Language filters select candidate battles. Overall reference ratings use the full task reference pool; a language breakdown uses references from that language.
Metrics receive judged rows. A metric that also needs reference labels can declare a `reference_battles` keyword argument. Both tables are listed separately in `evaluation.json` for graph runs.

Set preference conversion and calibration under `protocol.judge`.
Results use `evaluation.json`, the report and annotations; ratings and bootstraps
are in the report rather than separate Elo exports. To score saved rows again, pass
the manifest’s `artifacts.metric_data` path to `judgearena.artifacts.read_metric_data`
relative to the run directory.

## Multi-turn pairwise judging

Use the shared pairwise runner with these protocol settings:

```yaml
generation:
  mode: multi_turn_chat
judge:
  default_prompt_preset: default
  turns: all
```

Omitting `turns` judges each prepared example intact. `turns` accepts `all`,
`last`, or numbered turns such as `[1, 3]`. Numbered/all
comparisons require equally many answers from both candidates. `last` compares
complete histories, including histories of unequal length. Generation proceeds
one turn at a time using each candidate's own previous answers.
`generation.system_prompt` optionally sets the generation system message;
`generation.fallback_temperature` applies to categories absent from
`category_temperatures`. Generic defaults are no system message and `0.0`; the
MT-Bench task explicitly selects its original system message and `0.7` fallback.
An explicit model temperature overrides category routing.

Select `fastchat-pairwise` to use MT-Bench's renderer with any compatible dataset.
Its one/two-turn prompts require matching user questions across candidates.
Set reference routing in `judge.prompt_options.reference_categories`; see the
[packaged task](definitions/mt_bench/mt-bench.yaml) for the benchmark defaults.
FastChat combines swapped verdicts by agreement; ordinary presets keep per-pass
preferences.

MT-Bench templates accept `{question}`, `{answer_a}` and `{answer_b}` for one
turn, numbered fields such as `{question_1}` and `{answer_a_2}` for two turns,
and `{ref_answer_1}` and `{ref_answer_2}` for references. This format does not
support parsers requiring token logprobs.

## Multiple references

In a run config, set `model.baseline` to one opponent or a list. Each opponent gets the same selected prompts:

```yaml
model:
  name: Dummy/candidate
  baseline: [reference-a, reference-b]
```

Omit `model.baseline` to use the task’s opponent selection. If a pairwise task omits its baseline, the run must supply an opponent. A task can declare default references under `protocol`:

```yaml
baseline:
  strategy: all_references
  references: [reference-a, reference-b, reference-c]
```

The runner prepares each candidate answer once, then loads or generates the
references. Comparison rows keep `source_instruction_index` and have unique IDs.
The candidate must differ from the reference models. A run can override the list with `model.baseline`.
`wildbench-reward-mix` uses this policy and averages per-reference WB-Rewards equally.

## Independent evaluation

Use `runner: single_answer` to annotate one answer per instruction. Dataset
adapters return the same `CompletionData` contract: instructions plus optional
saved model outputs. Select the saved model through `model.name`; missing
answers are generated. `provided_messages` uses supplied conversation history.

```yaml
protocol:
  runner: single_answer
  generation:
    mode: provided_messages
  judge:
    default_prompt_preset: wildbench-score
  scoring:
    metrics:
      - metric: wildbench_score
        breakdown_by: [category]
```

The standard renderer supplies `{instruction}`, `{completion}`, their `_json`
forms, and dataset metadata such as `{checklist}` or `{history}`. Required
metadata is checked after saved answers are loaded and before generation. Each preset pairs its template with an
`OutputParser`: `parse_result()` returns a dataclass, a JSON-compatible value,
or `None` for an unparseable response. Parsed evidence is retained in `parsed`;
a `score` field is also exposed as the `score` column. This supports correctness
and criterion annotations without requiring scalar scores.

Metrics receive these annotations through the same `calculate_metrics` used by
pairwise evaluation. Omit `scoring` or use `metrics: []` to save annotations
without metrics. The runner returns the annotation dataframe. A baseline and
swapped judging are not used.

## Independent scoring

A single-answer score preset grades each candidate separately before comparing
its scores. MT-Bench-101 configures it as follows:

```yaml
limit_by: dialogue_uid
generation:
  mode: provided_messages
judge:
  default_prompt_preset: mt-bench-101
  minimum_score_by: [dialogue_uid, dialogue_id, task, ability, domain]
```

`limit_by` makes `run.sampling.limit` count complete groups. `minimum_score_by`
compares each model's minimum score per group; omit it to compare individual
rows. The `absolute_score` metric accepts `macro_by` to weight groups equally.
MT-Bench-101's adapter supplies the reference histories used by its prompt.

`judge.score_temperature` controls conversion of scalar score differences into
preferences (default `0.3`): `sigmoid(score_temperature * (score_B - score_A))`.
Choose it for your score scale; larger values give stronger preferences. Raw
scores are unchanged.

## Prompts and metrics

A prompt preset defines the judge's output format and parser. Metrics consume
annotation or battle dataframes. Select them in task YAML, with optional
parameters and breakdowns:

```yaml
scoring:
  metrics:
    - metric: pairwise_win_rate
      breakdown_by: [category]
```

Each `breakdown_by` field produces a separate breakdown. For example,
`[category, turn]` gives results per category and per turn, not per combination.

Task loading validates metric names and parameters. Runtime metric failures
produce warnings and an `error` entry in results; failed breakdowns appear in
`breakdown_errors`. Annotations are still saved. Meta-evaluation also accepts
custom metrics and breakdowns; metrics must account for its reference-pool rows.

Standard pairwise prompt templates can reference adapter metadata columns such
as `{history}` or `{checklist}`. Saved answers load before field validation,
so their metadata is available before generation starts.
The shared renderer supplies `{instruction}`, `{completion_a}`, `{completion_b}`
and their `_json` variants; these fields take precedence over source metadata
and follow the actual answer order.

Independent templates receive `{instruction}`, `{completion}`, their `_json`
variants, and adapter metadata. Within a `single_answer` protocol, use:

```yaml
judge:
  default_prompt_preset: single-score
scoring:
  metrics:
    - metric: mean_score
```

`single-score` gives one overall score from 1 to 10. `criteria-score` uses the
same rubric definitions as the pairwise `criteria` preset. Both use a packaged
default rubric, or a YAML file supplied through `judge.prompt.options.criteria_file`. It retains each criterion's
1–10 score in `parsed.details.criteria` and sets `score` to their equal-weight
mean. Missing or invalid criteria make that annotation unparsed.

`mean_score` averages available scores without normalization and reports sample
and missing counts. For custom prompt files using another numeric scale, choose
the `json-score` parser: it accepts a finite numeric `score` field and preserves
the remaining JSON evidence. Benchmark tasks keep their configured defaults;
these components can be selected in other task definitions.

For custom templates, parsers and configurable presets, see [prompt bundles](../prompts/README.md). Experiment-level prompt selection is covered in [configuration](../../docs/configuration.md#prompts).

Metrics implement `calculate(rows)` and `render(result)`; optional
`required_columns` are checked before calculation. Public entrypoints are available
from `judgearena`, including `register_dataset`, `register_prompt`,
`register_metric`, and `register_parser(name, parser)`. Duplicate names raise an
error. Task-family `register.py` files load once when components are listed or
resolved. External collections load through `load_tasks(definitions_root=...)`. See
[prompt registration](../prompts/registry.py), [parsers](../prompts/parsing.py)
and [metrics](../benchmarks/scoring.py).

A task family's `register.py` can publish adapters and metrics alongside its prompts:

```python
from judgearena.datasets.registry import register_dataset
from judgearena.benchmarks.scoring import register_metric
from judgearena.tasks.definitions.arena_hard.dataset import ArenaHardAdapter
from judgearena.tasks.definitions.arena_hard.metrics import ArenaHardV20Metric

register_dataset("arena_hard")(ArenaHardAdapter)
register_metric("arena_hard_v20")(ArenaHardV20Metric)
```

Shared adapters and metrics stay in the common modules. Task-local components can
also be referenced directly, without registration:

```yaml
dataset:
  adapter: ./dataset.py:MyDatasetAdapter
protocol:
  scoring:
    metrics:
      - metric: pairwise_win_rate
      - metric: ./metrics.py:MyMetric
        parameters: {threshold: 0.5}
```

Paths start beside the YAML that declares them, including inherited task files.
Adapters subclass `DatasetAdapter`; metrics implement the same `calculate` and
`render` methods as registered metrics. Metric parameters are constructor arguments.
Registered names remain available for shared components. Result dictionaries use
the configured metric selector as their key, including file references. When a
named external metric is copied for replay, its saved `name` preserves that result key.

Only load task definitions and Python files you trust. See [replay](../../docs/cache.md#replay-a-run) for copied components and their dependencies.

Metrics can request runtime inputs by declaring keyword parameters, for example
`calculate(self, rows, *, seed, references)`. Shared execution supplies accepted
arguments; other metrics need no signature changes. Metrics that use randomness
create their own generator from seed. `references` contains the
pairwise baselines, Elo anchor models, or meta-eval's selected model pool.

Independent scalar parsers return `ParsedScore` or `None`; other independent
annotations may use a custom serializable result. Parsers declare `result_type`,
and presets declare `judging_mode` as `pairwise` or `single_answer`.

## Add a workflow

If a benchmark needs a genuinely different evaluation algorithm:

1. Add its typed protocol under `schema/`.
2. Add that protocol to `ProtocolSpec` in `schema/task.py`.
3. Implement and register its benchmark runner.
4. Keep workflow-specific fields in that protocol; scoring algorithms belong in metrics.

Protocol fields use the same schema in task YAML and `RunConfig.protocol`. Runners consume those fields directly; a second config field is not needed. See [configuration](../../docs/configuration.md#inheritance-and-replacement) for inheritance, replacement and experiment overrides.

### Python judges

For a single-answer task, set `protocol.judge.checker: ./checks.py:grade` and omit the model judge. The function receives a DataFrame with the instruction, completion and dataset metadata. Return a Series of `ParsedScore` with the same index and order. Raise an error with the sample ID if a rule cannot run.

```python
import pandas as pd
from judgearena.prompts.parsing import ParsedScore

def grade(samples: pd.DataFrame) -> pd.Series:
    return samples.completion.eq(samples.expected).map(lambda ok: ParsedScore(float(ok)))
```

Here the adapter supplies `expected` and `mean_score` reports the pass rate. Replay reruns the checker on saved answers. Only load trusted Python components.

### M-IFEval

Set `M_IFEVAL_ROOT` to a clean [M-IFEval checkout](https://github.com/lightblue-tech/M-IFEval/tree/10b874dbf8c4ca25ed5d876e1d3226e7f3f9d0dc) at the linked revision. Set `M_IFEVAL_PYTHON` to the Python executable in your harness environment if it differs from JudgeArena's. Install the harness's scoring dependencies and language resources there, including spaCy's `es_core_news_sm` and `xx_sent_ud_sm` and NLTK's `punkt_tab`. The upstream harness checks for NLTK data on startup.

```sh
judgearena --task m-ifeval-eu --model.name "$MODEL"
```

Use `m-ifeval-fr`, `m-ifeval-es`, `m-ifeval-en` or `m-ifeval-ja` for one language. `m-ifeval-eu` selects English, Spanish and French. The base task includes English IFEval plus Spanish, French and Japanese M-IFEval. It reports strict and loose accuracy per prompt and per constraint, pooled and by language. Scoring uses seed 42 for Python and language detection. A release saves the rules and wrapper. Scoring still requires the pinned harness.

### Multi-IF

Set `MULTI_IF_ROOT` to a clean [Multi-IF checkout](https://github.com/facebookresearch/Multi-IF/tree/1cdb53ed18499ad729e0766e5d3099dd5344406f) at the linked revision. The checker needs pandas, SciPy, NLTK (including `punkt_tab`), langdetect, emoji and PyThaiNLP. Set `MULTI_IF_PYTHON` to its Python executable if you use a separate environment.

```sh
judgearena --task multi-if-fr --model.name "$MODEL"
```

`multi-if` includes eight languages. `multi-if-eu` selects English, French, Spanish, Italian and Portuguese. Each model answers the same follow-ups using its own history. Keep the full `messages` column for replay.

Each turn reports strict and loose accuracy per prompt and per constraint. `overall` averages those four values. Only conversations reaching a turn count toward its scores. The checker seeds Python per conversation and language detection at 42. The [dataset license](https://huggingface.co/datasets/facebook/Multi-IF) is CC BY-NC 2.0.
