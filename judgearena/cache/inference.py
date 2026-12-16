"""Lazy model preparation and inference-cache context."""

from __future__ import annotations

import json
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import dataclass, field
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, ClassVar, Literal, NotRequired, TypedDict

import pandas as pd

from judgearena.cache.sqlite import (
    COMPLETION_DB_NAME,
    JUDGEMENT_DB_NAME,
    CacheKind,
    CompletionCache,
    JudgementCache,
    cache_folder,
    stable_json_dumps,
    write_descriptor,
)
from judgearena.constants import (
    INFERENCE_CACHE_SCHEMA_VERSION,
    VLLM_DEFAULT_TEMPERATURE,
    VLLM_DEFAULT_TOP_P,
)
from judgearena.inference import InferenceResult, validate_decision_input

_ROLE_MAP = {"human": "user", "ai": "assistant", "system": "system"}
VLLM_EXECUTION_ONLY_KWARGS = {
    "enforce_eager",
    "gpu_memory_utilization",
    "tensor_parallel_size",
}
SGLANG_EXECUTION_ONLY_KWARGS = {
    "dp_size",
    "mem_fraction_static",
    "tp_size",
}

InputMode = Literal["chat", "text", "decision"]
_PROVIDER_INPUT_MODES: dict[str, InputMode] = {
    "ChatOpenAI": "chat",
    "Dummy": "chat",
    "LlamaCpp": "text",
    "OpenAI": "text",
    "OpenRouter": "chat",
    "SGLang": "chat",
    "Together": "text",
    "VLLM": "chat",
}


def provider_input_mode(provider: str) -> InputMode | None:
    return _PROVIDER_INPUT_MODES.get(provider)


def _canonical_messages(input_item: Any) -> list[dict[str, Any]]:
    if isinstance(input_item, str):
        return [{"role": "user", "content": input_item}]
    if hasattr(input_item, "to_messages"):
        return [
            {
                "role": _ROLE_MAP.get(message.type, message.type),
                "content": message.content,
            }
            for message in input_item.to_messages()
        ]
    raise TypeError(f"Unsupported inference input: {type(input_item)!r}")


def canonicalize_model_input(input_item: Any, input_mode: InputMode) -> str:
    """Serialize the chat messages or flattened text sent to a provider."""
    if input_mode == "decision":
        validate_decision_input(input_item)
        return json.dumps(
            {"type": "decision", **input_item},
            sort_keys=True,
            ensure_ascii=False,
            allow_nan=False,
        )
    if input_mode == "text":
        if isinstance(input_item, str):
            text = input_item
        elif hasattr(input_item, "to_string"):
            text = input_item.to_string()
        else:
            raise TypeError(f"Unsupported inference input: {type(input_item)!r}")
        payload = {"type": "text", "text": text}
    else:
        payload = {"type": "messages", "messages": _canonical_messages(input_item)}
    return stable_json_dumps(payload)


def build_model_descriptor(
    provider: str,
    model_name: str,
    resolved_kwargs: dict[str, Any],
    endpoint: str | None = None,
    *,
    input_mode: InputMode | None = None,
) -> dict[str, Any] | None:
    """Describe output-affecting settings without constructing the backend.

    Omitted hosted settings retain provider defaults. Local-engine versions are
    part of the key. VLLM tokenizer-template changes require a distinct model
    revision or an explicit ``chat_template``.
    """
    input_mode = input_mode or provider_input_mode(provider)
    if input_mode is None:
        return None

    descriptor_kwargs = resolved_kwargs.copy()
    if provider in {"VLLM", "SGLang"}:
        descriptor_kwargs["temperature"] = (
            VLLM_DEFAULT_TEMPERATURE
            if descriptor_kwargs.get("temperature") is None
            else descriptor_kwargs["temperature"]
        )
        descriptor_kwargs["top_p"] = (
            VLLM_DEFAULT_TOP_P
            if descriptor_kwargs.get("top_p") is None
            else descriptor_kwargs["top_p"]
        )
        descriptor_kwargs["chat_template"] = descriptor_kwargs.get("chat_template")
        descriptor_kwargs = {
            key: value
            for key, value in descriptor_kwargs.items()
            if key not in VLLM_EXECUTION_ONLY_KWARGS
            and not (provider == "SGLang" and key in SGLANG_EXECUTION_ONLY_KWARGS)
        }

    descriptor = {
        "schema_version": INFERENCE_CACHE_SCHEMA_VERSION,
        "provider": provider,
        "model": model_name,
        "input_mode": input_mode,
        "model_kwargs": descriptor_kwargs,
    }
    if provider == "VLLM":
        descriptor["backend_version"] = importlib_metadata.version("vllm")
    elif provider == "SGLang":
        descriptor["backend_version"] = importlib_metadata.version("sglang")
    elif provider == "LlamaCpp":
        descriptor["backend_version"] = importlib_metadata.version("llama-cpp-python")
    if endpoint is not None:
        descriptor["endpoint"] = endpoint.rstrip("/")
    return descriptor


class CompletionCacheRowMetadata(TypedDict):
    instruction_id: str


class JudgementCacheRowMetadata(TypedDict):
    instruction_id: str
    model_a: str | None
    model_b: str | None
    orientation: NotRequired[str | None]


CacheRowMetadata = CompletionCacheRowMetadata | JudgementCacheRowMetadata


@dataclass
class PreparedModel:
    """Carry cache identity while deferring backend construction until a miss."""

    model_spec: str
    descriptor: dict[str, Any] | None
    factory: Callable[[], Any]
    cache: InferenceCache[Any] | None = None
    prepare_input: Callable[[InputMode], PreparedModel] | None = None
    _model: Any = field(default=None, init=False, repr=False)

    def materialize(self) -> Any:
        if self._model is None:
            self._model = self.factory()
        return self._model

    def release(self) -> None:
        """Shut down a materialized local engine that frees memory only at exit."""
        model, self._model = self._model, None
        shutdown = getattr(model, "shutdown", None)
        if callable(shutdown):
            shutdown()


@dataclass(frozen=True)
class InferenceCache[CacheRowMetadataT: CacheRowMetadata](ABC):
    """Share cache lifecycle while subclasses define role-specific rows."""

    store_root: Path
    task: str
    pushed_by: str = "judgearena"

    kind: ClassVar[CacheKind]
    db_name: ClassVar[str]
    store_type: ClassVar[type[CompletionCache] | type[JudgementCache]]

    def open_store(self, model: PreparedModel) -> CompletionCache | JudgementCache:
        assert model.descriptor is not None
        folder = cache_folder(
            self.store_root,
            self.kind,
            self.task,
            model.model_spec,
            model.descriptor,
        )
        write_descriptor(folder, model.descriptor)
        return self.store_type(folder / self.db_name)

    def save_outputs(
        self,
        store: CompletionCache | JudgementCache,
        model: PreparedModel,
        input_texts: list[str],
        outputs: list[Any],
        metadata: list[CacheRowMetadataT],
        indices: list[int],
    ) -> None:
        rows = [
            self.make_row(
                model=model,
                input_text=input_texts[index],
                output=output,
                metadata=metadata[index],
            )
            for index, output in zip(indices, outputs, strict=True)
        ]
        store.save(pd.DataFrame(rows), pushed_by=self.pushed_by)

    @abstractmethod
    def make_row(
        self,
        *,
        model: PreparedModel,
        input_text: str,
        output: Any,
        metadata: CacheRowMetadataT,
    ) -> dict[str, Any]:
        """Convert one inference output to its role-specific storage row."""

    @abstractmethod
    def cached_result(self, row: pd.Series) -> InferenceResult:
        """Restore output fields from a stored row."""


class CompletionInferenceCache(InferenceCache[CompletionCacheRowMetadata]):
    """Cache generated model completions."""

    kind = "completions"
    db_name = COMPLETION_DB_NAME
    store_type = CompletionCache

    def make_row(
        self,
        *,
        model: PreparedModel,
        input_text: str,
        output: Any,
        metadata: CompletionCacheRowMetadata,
    ) -> dict[str, Any]:
        return {
            "input_text": input_text,
            "completion": output.text,
            "benchmark": self.task,
            "instruction_id": metadata["instruction_id"],
            "model": model.model_spec,
        }

    def cached_result(self, row: pd.Series) -> InferenceResult:
        return InferenceResult(text=str(row["completion"]))


class JudgementInferenceCache(InferenceCache[JudgementCacheRowMetadata]):
    """Cache raw judge completions."""

    kind = "judgements"
    db_name = JUDGEMENT_DB_NAME
    store_type = JudgementCache

    def make_row(
        self,
        *,
        model: PreparedModel,
        input_text: str,
        output: Any,
        metadata: JudgementCacheRowMetadata,
    ) -> dict[str, Any]:
        return {
            "judge_input": input_text,
            "judge_completion": output.text,
            "benchmark": self.task,
            "instruction_id": metadata["instruction_id"],
            "model_a": metadata["model_a"],
            "model_b": metadata["model_b"],
            "judge": model.model_spec,
            "top_logprobs": output.first_token_top_logprobs,
            "orientation": metadata.get("orientation"),
        }

    def cached_result(self, row: pd.Series) -> InferenceResult:
        top_logprobs = row["top_logprobs"]
        return InferenceResult(
            text=str(row["judge_completion"]),
            first_token_top_logprobs=(
                json.loads(top_logprobs) if pd.notna(top_logprobs) else None
            ),
        )
