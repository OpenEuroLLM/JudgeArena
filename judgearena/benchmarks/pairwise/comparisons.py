"""Prepare text or conversation comparisons from loaded and generated outputs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import replace
from typing import TYPE_CHECKING, Literal

import pandas as pd

from judgearena.benchmarks.execution import (
    build_completion_cache,
    build_generation_kwargs,
    complete_missing,
    load_or_generate_completions,
)
from judgearena.benchmarks.pairwise.baselines import BaselinePlan, resolve_baseline_plan
from judgearena.datasets.data import CompletionData, _require_columns, validate_messages
from judgearena.generate import (
    generate_base,
    generate_instructions,
    generate_messages,
    generate_multiturn,
)

if TYPE_CHECKING:
    from judgearena.config import RunConfig, SamplingArgs


def load_conversations(
    cfg: RunConfig,
    data: CompletionData,
    questions: pd.DataFrame,
    model: str,
    *,
    role: Literal["A", "B"],
) -> pd.DataFrame:
    """Reuse complete saved conversations and generate missing rows by ID."""
    existing = data.model_output_rows(model, instruction_ids=questions.index)
    if existing is not None and existing["completion"].notna().any():
        _require_columns(existing, {"messages"}, "Saved conversation outputs")
        for messages in existing.loc[existing["completion"].notna(), "messages"]:
            validate_messages(messages)

    def generate(pending):
        generation = cfg.resolved_task.spec.protocol.generation
        kwargs = build_generation_kwargs(cfg, model, role=role)
        temperatures = (
            None if "temperature" in kwargs else dict(generation.category_temperatures)
        )
        return generate_multiturn(
            questions=pending,
            model=model,
            truncate_input_chars=cfg.generation.truncate_all_input_chars,
            use_tqdm=cfg.run.use_tqdm,
            temperature_config=temperatures,
            fallback_temperature=generation.fallback_temperature,
            system_prompt=generation.system_prompt,
            strip_thinking_before_history=cfg.judge.strip_thinking_before_judging,
            inference_cache=build_completion_cache(cfg),
            **kwargs,
        ).set_index("instruction_index")

    return complete_missing(questions, existing, generate, model=model).assign(
        model=model
    )


def conversation_comparisons(
    frame: pd.DataFrame,
    turns: Literal["all", "last"] | tuple[int, ...] | None = None,
    *,
    source_ids: pd.Series | None = None,
    allow_empty: bool = False,
) -> pd.DataFrame:
    """Expand each candidate pair into selected assistant-ending prefixes.

    `last` compares complete conversations, including histories of unequal length.
    Numbered turns compare matching assistant positions. Human labels attached to
    a whole conversation are only retained on its complete comparison.
    """
    if turns is None:
        return frame
    _require_columns(frame, {"messages_a", "messages_b"}, "Turn selection")
    rows = []
    for identity, row in frame.iterrows():
        a, b = row["messages_a"], row["messages_b"]
        validate_messages(a)
        validate_messages(b)
        ends_a = [
            i + 1 for i, message in enumerate(a) if message["role"] == "assistant"
        ]
        ends_b = [
            i + 1 for i, message in enumerate(b) if message["role"] == "assistant"
        ]
        if turns == "last":
            selected = [max(len(ends_a), len(ends_b))]
        else:
            if len(ends_a) != len(ends_b):
                raise ValueError(
                    "Turn-wise comparisons require equally many answers; use turns='last' for complete conversations."
                )
            selected = (
                range(1, len(ends_a) + 1)
                if turns == "all"
                else sorted(set(turns) & set(range(1, len(ends_a) + 1)))
            )
        for turn in selected:
            prefix_a = a if turns == "last" else a[: ends_a[turn - 1]]
            prefix_b = b if turns == "last" else b[: ends_b[turn - 1]]
            item = {
                **row.to_dict(),
                "comparison_id": f"{identity}:turn-{turn}",
                "source_instruction_index": identity
                if source_ids is None
                else source_ids.loc[identity],
                "question_id": row.get("question_id", identity),
                "turn": turn,
                "messages_a": prefix_a,
                "messages_b": prefix_b,
                "completion_a": prefix_a[-1]["content"],
                "completion_b": prefix_b[-1]["content"],
            }
            if "instruction_id" in row:
                item["instruction_id"] = f"{row['instruction_id']}:turn-{turn}"
            if "reference_pref" in item and (
                len(prefix_a) != len(a) or len(prefix_b) != len(b)
            ):
                item["reference_pref"] = float("nan")
            rows.append(item)
    if not rows:
        if allow_empty:
            return frame.iloc[:0].copy()
        raise ValueError("No conversation turns match the judging selection.")
    return pd.DataFrame(rows).set_index("comparison_id")


def prepare_reference_comparisons(
    sample: pd.DataFrame, *, turns=None, allow_empty=False
) -> pd.DataFrame:
    """Use physical battle IDs for judging normalized reference comparisons."""
    comparisons = sample.set_index("battle_id", drop=False).assign(
        instruction_id=sample["battle_id"].to_numpy(), cache_orientation="direct"
    )
    return conversation_comparisons(comparisons, turns, allow_empty=allow_empty)


def select_reference_battles(battles: pd.DataFrame) -> pd.DataFrame:
    """Select observed reference labels for reference-based sampling or scoring."""
    if "reference_pref" not in battles:
        raise ValueError("This evaluation requires reference preferences.")
    selected = battles.loc[battles["reference_pref"].notna()].copy()
    if selected.empty:
        raise ValueError("This evaluation requires observed reference preferences.")
    return selected


def preload_model_outputs(data: CompletionData, models: list[str]) -> CompletionData:
    """Load requested saved outputs once, before prompt validation or generation."""
    if data.model_output_loader is None:
        return data
    frames = [
        outputs
        for model in dict.fromkeys(models)
        if (outputs := data.model_outputs_for(model)) is not None
    ]
    return replace(
        data,
        model_outputs=pd.concat(frames, ignore_index=True) if frames else None,
        model_output_loader=None,
    )


def select_rows(
    frame: pd.DataFrame,
    sampling: SamplingArgs,
    *,
    seed: int,
    limit_by: str | None = None,
) -> pd.DataFrame:
    """Select rows, counting whole instruction groups when the task defines them."""
    if sampling.limit is None and sampling.per_group is None:
        return frame
    units = frame
    if limit_by is not None:
        units = frame.drop_duplicates(limit_by)
        if sampling.per_group is not None and (
            len(frame.drop_duplicates([limit_by, sampling.group_by])) != len(units)
        ):
            raise ValueError(
                f"Each {limit_by} must belong to one {sampling.group_by} for per-group sampling."
            )
    if sampling.per_group is not None:
        units = units.groupby(units[sampling.group_by]).head(sampling.per_group)
    if sampling.method == "random":
        units = units.sample(n=min(sampling.limit, len(units)), random_state=seed)
    elif sampling.limit is not None:
        units = units.head(sampling.limit)
    if limit_by is not None:
        return frame.loc[frame[limit_by].isin(units[limit_by])]
    return units


def select_instructions(cfg, instructions):
    selected = select_rows(
        instructions,
        cfg.run.sampling,
        seed=cfg.run.seed,
        limit_by=cfg.resolved_task.spec.protocol.limit_by,
    )
    if selected.empty:
        raise ValueError("No instructions selected for evaluation.")
    return selected


def prepare_completion_inputs(
    cfg: RunConfig,
    instructions: pd.DataFrame,
    *,
    baseline_plan: BaselinePlan | None = None,
) -> tuple[pd.DataFrame, BaselinePlan | None]:
    """Apply the run's sampling settings to the instruction table.

    Return the selected rows and the supplied baseline assignments, resolving
    assignments from the task when pairwise evaluation needs them.
    """
    assert cfg.resolved_task is not None
    runner = cfg.resolved_task.spec.protocol.runner
    if runner not in {"single_answer", "pairwise"}:
        raise ValueError(f"Runner {runner!r} does not evaluate candidate completions")
    selected = select_instructions(cfg, instructions)
    if baseline_plan is None and cfg.stage == "evaluate" and runner == "pairwise":
        baseline_plan = resolve_baseline_plan(
            task_id=cfg.task,
            task=cfg.resolved_task,
            runtime_baseline=cfg.model.baseline,
            instructions=selected,
        )
    return selected, baseline_plan


def prepare_answers(
    cfg,
    data: CompletionData,
    selected: pd.DataFrame,
    model: str,
    *,
    role: Literal["A", "B"],
) -> pd.DataFrame:
    """Load saved answers and generate missing ones using the task's input format."""
    _require_columns(selected, {"instruction"}, "Model evaluation")
    generation = cfg.resolved_task.spec.protocol.generation
    if generation.mode == "multi_turn_chat":
        return load_conversations(cfg, data, selected, model, role=role)
    answers = data.model_output_rows(model, instruction_ids=selected.index)
    if answers is None or answers["completion"].isna().any():
        inputs = selected["instruction"]
        if generation.mode == "provided_messages":
            _require_columns(selected, {"messages"}, "Provided-history generation")
            inputs = selected["messages"]
        inputs = inputs.set_axis(selected.get("instruction_id", selected.index))
        answers = load_or_generate_completions(
            cfg,
            model,
            inputs,
            answers,
            role=role,
            generate={
                "base_completion": generate_base,
                "single_turn_chat": generate_instructions,
                "provided_messages": generate_messages,
            }[generation.mode],
            use_tqdm=cfg.run.use_tqdm,
        ).set_axis(selected.index)
    if generation.mode == "provided_messages" and "messages" in selected:
        messages = answers.get(
            "messages", pd.Series(None, index=selected.index, dtype=object)
        )
        answers["messages"] = [
            saved
            if isinstance(saved, list)
            else history + [{"role": "assistant", "content": completion}]
            for saved, history, completion in zip(
                messages, selected["messages"], answers["completion"], strict=True
            )
        ]
    return answers


def prepare_baseline_answers(
    cfg: RunConfig,
    data: CompletionData,
    instructions: pd.DataFrame,
    baseline_plan: BaselinePlan,
) -> Iterator[tuple[str, pd.DataFrame]]:
    """Yield each baseline's name and answers for its assigned instruction IDs."""
    assignments = baseline_plan.aligned_to(instructions.index)
    for model in baseline_plan.unique_models:
        ids = assignments.index[(assignments == model).to_numpy()]
        yield model, prepare_answers(cfg, data, instructions.loc[ids], model, role="B")


def assemble_comparisons(
    instructions: pd.DataFrame, answers_a: pd.DataFrame, answers_b: pd.DataFrame
) -> pd.DataFrame:
    """Align selected answer rows by input ID, retaining metadata and conversations.

    Inputs and answers have unique input IDs as their index. Reference labels
    belong to the original answer pair and are not inherited by new pairs.
    """
    metadata = instructions.drop(
        columns=["reference_pref", "pref", "pref_hard", "winner"]
        + [column for column in instructions if column.endswith(("_a", "_b"))],
        errors="ignore",
    )
    return metadata.join(answers_a.add_suffix("_a"), validate="one_to_one").join(
        answers_b.add_suffix("_b"), validate="one_to_one"
    )


def prepare_comparisons(
    cfg: RunConfig,
    data: CompletionData,
    instructions: pd.DataFrame,
    baseline_plan: BaselinePlan,
    *,
    answers: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Return comparisons and their explicit source-instruction routing IDs."""
    generation = cfg.resolved_task.spec.protocol.generation
    provided_messages = generation.mode == "provided_messages"

    a = (
        answers
        if answers is not None
        else prepare_answers(cfg, data, instructions, cfg.model.name, role="A")
    )
    frames = [
        assemble_comparisons(instructions.loc[b.index], a.loc[b.index], b)
        for _, b in prepare_baseline_answers(cfg, data, instructions, baseline_plan)
    ]
    frame = pd.concat(frames)
    if frame.index.is_unique:
        frame = frame.loc[instructions.index]
        source_ids = pd.Series(frame.index, index=frame.index)
    else:
        frame["source_instruction_index"] = frame.index
        frame.index = pd.RangeIndex(len(frame), name="comparison_id")
        source_ids = frame["source_instruction_index"].copy()
    if "question_id" not in frame:
        frame["question_id"] = source_ids
    # Supplied histories may carry stable turn IDs for generation and judging.
    internal = (
        ["cache_orientation"]
        if provided_messages
        else ["instruction_id", "cache_orientation"]
    )
    frame = frame.drop(columns=internal, errors="ignore")
    if cfg.resolved_task.spec.protocol.judge.turns is not None:
        frame = conversation_comparisons(
            frame, cfg.resolved_task.spec.protocol.judge.turns, source_ids=source_ids
        )
        source_ids = frame["source_instruction_index"].copy()
    return frame, source_ids
