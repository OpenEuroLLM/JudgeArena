# Changelog

## 0.4.0

### Added

- Compare models and evaluate judges on AI Arenaen and MT-Bench human judgments.
- Evaluate judges on HelpSteer2, HelpSteer3, JudgeBench, XSTest-Response and M-RewardBench. M-RewardBench also measures agreement across translations.
- Run local inference with SGLang using the `judgearena[sglang]` extra.

### Updating from 0.3.0

- For custom preference tasks, replace `runner: meta_eval` with `runner: pairwise` and `evaluate: judge` under `protocol`. Use `runner: single_answer` for classification or response scoring.
- Tasks can now declare sampling defaults. Override them with `run.sampling`. For arena judge evaluations, set `run.sampling.top_models` and `run.sampling.battles_per_model` to control the comparison pool.

## 0.3.0

### Added

- Create a versioned leaderboard, evaluate checkpoints against the same inputs and judge, and collect their scores with `judgearena leaderboard`.
- Generate answers with `--stage generate` and judge them later with `--answers`.
- Run EU-Guard with guard models or rubric-based judges. Use task-local Python checkers for M-IFEval and Multi-IF.
- Configure structured decision judges and pass model or judge sampling options through `sampling_kwargs`.

### Changed

- Configure opponent selection with `protocol.baseline`. Pairwise evaluation supports multiple baselines and recorded opponents. Choose win rate, joint Elo or frozen Elo through `protocol.scoring.metrics`.
- WildBench uses the upstream display scale, weighting and judge input limits. Scores from earlier versions are not directly comparable.
- Multi-IF scores each visible answer and keeps the original conversation for replay.

### Fixed

- Reuse the inference event loop across batches and close it when the worker exits.
- Reject missing Elo anchors and exclude bootstrap draws that lose models or disconnect the win graph.

### Updating from 0.2.0

- Replace `generation.n_instructions` with `run.sampling.limit`. Move language filters from `elo.languages` to `run.filters.lang`. Supported legacy options still load with a warning.
- New LMArena tasks default to frozen ratings. Set `fit_mode: joint` in the Bradley–Terry metric parameters to refit all models together.
- Update report readers to use `task` instead of `arena`, and `model_a` and `model_b` instead of `model_A` and `model_B`.

## 0.2.0

- Define benchmarks in task YAML and customize runs with config files or CLI overrides.
- Keep benchmark adapters, metrics, parsers and prompt bundles beside their tasks. Register reusable names or reference Python components directly.
- Merge partial config overrides with task defaults and save resolved settings, templates and external components for replay.
- Prepare effective task data and scoring assets for offline runs.
- Organize the README and add guides for configuration, models, benchmarks and caching.

### Updating from 0.1.0

Use the `judgearena` command with `--task`, `--model.name`, `--model.baseline` and `--judge.model` instead of the old script arguments. Use `--config_path run.yaml` for YAML configs. Task names and defaults are listed by `judgearena tasks list` and `judgearena tasks show <task> --resolved`.

Python 3.12 or later is required. Local inference remains optional through the `vllm` and `llamacpp` extras.
