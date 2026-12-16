"""Model/inference layer: provider wrappers, the vLLM engine, and batched inference."""

from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import time
import warnings
from collections.abc import Mapping
from contextvars import copy_context
from dataclasses import replace
from threading import local
from urllib import request
from weakref import finalize

from langchain_community.llms import LlamaCpp
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from pandas.errors import DatabaseError
from tqdm.asyncio import tqdm
from tqdm.contrib.logging import logging_redirect_tqdm

from judgearena.cache.inference import (
    CacheRowMetadata,
    InferenceCache,
    InputMode,
    PreparedModel,
    build_model_descriptor,
    canonicalize_model_input,
)
from judgearena.cache.sqlite import input_hash
from judgearena.constants import (
    VLLM_DEFAULT_TEMPERATURE,
    VLLM_DEFAULT_TOP_P,
    VLLM_REASONING_END_STR,
    VLLM_REASONING_START_STR,
)
from judgearena.inference import InferenceResult, validate_decision_input
from judgearena.log import get_logger
from judgearena.usage import RequestUsage, RunUsage, record_usage
from judgearena.utils.io import safe_parse_int

logger = get_logger(__name__)


class _ThreadInferenceRuntime:
    """Keep HTTP clients on one loop until their worker thread exits."""

    def __init__(self):
        self.runner = asyncio.Runner(loop_factory=asyncio.new_event_loop)
        finalize(self, self.runner.close)


_inference_runtime = local()

_CACHE_OPERATION_ERRORS = (OSError, sqlite3.Error, DatabaseError)

DEFAULT_VLLM_JUDGE_THINKING_TOKEN_BUDGET = 512
_THINKING_MODEL_PARSER_BY_SUBSTRING = (
    ("qwen3", "qwen3"),
    ("smollm3", "qwen3"),
    ("olmo-3-7b-think", "olmo3"),
)

_VLLM_INIT_RETRY_SIGNATURES = (
    "cudaErrorDevicesUnavailable",
    "CUDA-capable device(s) is/are busy or unavailable",
    "CUDA error: initialization error",
)
_VLLM_INIT_MAX_ATTEMPTS = safe_parse_int("JUDGEARENA_VLLM_INIT_MAX_ATTEMPTS") or 4
_VLLM_INIT_BACKOFF_SECONDS = (
    safe_parse_int("JUDGEARENA_VLLM_INIT_BACKOFF_SECONDS") or 20
)


def _split_model_spec(model_spec: str) -> tuple[str, str]:
    provider, sep, model_name = model_spec.partition("/")
    if not sep:
        return model_spec, ""
    return provider, model_name


def is_thinking_model(model_name: str) -> bool:
    """Return True for reasoning models that emit `<think>...</think>` traces.

    Covers the Qwen3 family (e.g. `Qwen/Qwen3.5-9B`) and SmolLM3 (e.g.
    `HuggingFaceTB/SmolLM3-3B`) plus `allenai/Olmo-3-7B-Think`; all emit
    `<think>`/`</think>` traces so vLLM's budget enforcement and our
    tag-stripping apply uniformly. Matching is case-insensitive to tolerate
    mixed-case HF repo ids like `HuggingFaceTB/SmolLM3-3B`.
    """
    return _default_reasoning_parser_for_model(model_name) is not None


def _default_reasoning_parser_for_model(model_name: str) -> str | None:
    lowered = model_name.lower()
    for token, reasoning_parser in _THINKING_MODEL_PARSER_BY_SUBSTRING:
        if token in lowered:
            return reasoning_parser
    return None


def build_default_judge_model_kwargs(
    judge_model: str,
    engine_kwargs: dict[str, object],
    *,
    judge_engine_kwargs_override: dict[str, object] | None = None,
    default_response_format: str | None = None,
) -> dict[str, object]:
    """Copy judge engine kwargs and add supported built-in defaults."""
    provider, model_name = _split_model_spec(judge_model)
    judge_model_kwargs = dict(engine_kwargs) if provider in {"VLLM", "SGLang"} else {}
    if judge_engine_kwargs_override:
        judge_model_kwargs.update(judge_engine_kwargs_override)
    if default_response_format and provider in {"ChatOpenAI", "OpenRouter"}:
        options = dict(judge_model_kwargs.get("model_kwargs") or {})
        if "response_format" not in judge_model_kwargs:
            options.setdefault("response_format", {"type": default_response_format})
            judge_model_kwargs["model_kwargs"] = options
    if provider == "VLLM":
        if "thinking_token_budget" not in judge_model_kwargs and is_thinking_model(
            model_name
        ):
            judge_model_kwargs["thinking_token_budget"] = (
                DEFAULT_VLLM_JUDGE_THINKING_TOKEN_BUDGET
            )
        # FP8 weights leave little KV headroom on consumer-class GPUs; default
        # to FP8 KV cache so judges like Skywork-70B-FP8 fit comfortably on
        # 2x L40S at 32k context. Explicit caller overrides still win.
        if "kv_cache_dtype" not in judge_model_kwargs and "fp8" in model_name.lower():
            judge_model_kwargs["kv_cache_dtype"] = "fp8"
    return judge_model_kwargs


def _resolve_chat_template_kwargs(
    *,
    explicit_chat_template_kwargs: dict[str, object] | None,
    disable_thinking: bool,
) -> dict[str, object] | None:
    chat_template_kwargs = dict(explicit_chat_template_kwargs or {})
    if disable_thinking and "enable_thinking" not in chat_template_kwargs:
        chat_template_kwargs["enable_thinking"] = False

    return chat_template_kwargs or None


def _is_retryable_error(e: Exception) -> bool:
    """Return True if the exception is a transient server error that should be retried.

    Handles three formats:
    - String representation contains the HTTP code (most providers)
    - ValueError raised by langchain-openai with a dict arg: {'message': ..., 'code': 429}
    - json.JSONDecodeError when a gateway returns a non-JSON (e.g. HTML) body
    """
    # langchain-openai raises ValueError(response_dict.get("error")) where the
    # error value is a dict like {'message': '...', 'code': 408}
    _RETRYABLE_CODES = {408, 429, 502, 503, 504}
    if isinstance(e, ValueError) and e.args:
        arg = e.args[0]
        if isinstance(arg, dict) and arg.get("code") in _RETRYABLE_CODES:
            return True

    # Gateways (e.g. OpenRouter) intermittently return non-JSON error bodies that
    # surface as JSONDecodeError while parsing the response. These are transient
    # and safe to retry. JSONDecodeError subclasses ValueError but carries a
    # string arg, so it bypasses the dict-code check above.
    if isinstance(e, json.JSONDecodeError):
        return True

    error_str = str(e)
    return (
        any(str(code) in error_str for code in _RETRYABLE_CODES)
        or "rate" in error_str.lower()
        or "Expecting value" in error_str
        or "JSONDecodeError" in error_str
    )


def _init_llm_with_retry(llm_cls, **kwargs):
    """Instantiate ``vllm.LLM`` with retries on transient GPU-init races."""
    last_exc: Exception | None = None
    for attempt in range(1, _VLLM_INIT_MAX_ATTEMPTS + 1):
        try:
            return llm_cls(**kwargs)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            if not any(sig in message for sig in _VLLM_INIT_RETRY_SIGNATURES):
                raise
            last_exc = exc
            if attempt == _VLLM_INIT_MAX_ATTEMPTS:
                break
            delay = _VLLM_INIT_BACKOFF_SECONDS * (2 ** (attempt - 1))
            warnings.warn(
                f"vLLM init attempt {attempt}/{_VLLM_INIT_MAX_ATTEMPTS} failed "
                f"with transient GPU-init signature ({message.splitlines()[0]}); "
                f"sleeping {delay}s before retry.",
                RuntimeWarning,
                stacklevel=2,
            )
            time.sleep(delay)
    assert last_exc is not None
    raise last_exc


class DummyModel:
    def __init__(self, name: str, **init_kwargs):
        self.name = name
        self.init_kwargs = dict(init_kwargs)
        self.message = "/".join(name.split("/")[1:])

    def batch(self, inputs, **invoke_kwargs) -> list[str]:
        return [self.message] * len(inputs)

    def invoke(self, input, **invoke_kwargs) -> str:
        return self.message

    async def ainvoke(self, input, **invoke_kwargs):
        return self.message


class DecisionsModel:
    """Send rendered text and named questions to a Decisions-compatible endpoint.

    The complete JSON response is retained as text so existing parsers and caches
    preserve probabilities and other decision details without a separate format.
    """

    def __init__(self, model, *, endpoint, api_key_env=None, timeout=120):
        self.model = model
        self.endpoint = endpoint
        self.api_key_env = api_key_env
        self.timeout = timeout

    def invoke(self, input, **_kwargs):
        validate_decision_input(input)
        headers = {"Content-Type": "application/json"}
        if self.api_key_env:
            key = os.getenv(self.api_key_env)
            if not key:
                raise ValueError(f"Set {self.api_key_env} for the decision endpoint.")
            headers["Authorization"] = f"Bearer {key}"
        payload = {"model": self.model, **input}
        req = request.Request(
            self.endpoint,
            data=json.dumps(payload, allow_nan=False).encode(),
            headers=headers,
        )
        with request.urlopen(req, timeout=self.timeout) as response:
            result = json.load(response)
        answers = result.get("answers") if isinstance(result, dict) else None
        if (
            not isinstance(answers, dict)
            or not input["questions"].keys() <= answers.keys()
        ):
            raise ValueError("Decision endpoint did not return the requested answers.")
        usage = result.get("usage") or {}
        return AIMessage(
            content=json.dumps(result),
            response_metadata={
                "model": result.get("model", self.model),
                "token_usage": {
                    "prompt_tokens": usage.get("input_tokens"),
                    "completion_tokens": usage.get("output_tokens"),
                    "cost": usage.get("cost"),
                },
            },
        )

    def batch(self, inputs, **kwargs):
        return [self.invoke(item, **kwargs) for item in inputs]

    async def ainvoke(self, input, **kwargs):
        return await asyncio.to_thread(self.invoke, input, **kwargs)


class ChatVLLM:
    """VLLM wrapper that auto-detects whether to use chat() or generate().

    Chat template handling:
        - If ``chat_template`` is explicitly provided, always uses ``llm.chat()``
          with that template (useful for models whose tokenizer lacks a template
          but you know the correct one).
        - If the tokenizer defines a chat template, uses ``llm.chat()`` and lets
          vLLM apply the tokenizer's template automatically.
        - If no chat template is found (typical for base/pretrained models),
          falls back to ``llm.generate()`` and emits a warning.  This avoids the
          ``ValueError`` raised by ``transformers >= v4.44`` which removed the
          default chat template.
    """

    def __init__(
        self,
        model: str,
        max_tokens: int = 8192,
        chat_template: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        top_logprobs: int | None = None,
        sampling_kwargs: dict | None = None,
        **vllm_kwargs,
    ):
        from vllm import LLM, SamplingParams
        from vllm.config.reasoning import ReasoningConfig

        self.model_path = model
        self.max_tokens = max_tokens
        disable_thinking = bool(vllm_kwargs.pop("disable_thinking", False))
        thinking_token_budget = vllm_kwargs.pop("thinking_token_budget", None)
        explicit_chat_template_kwargs = vllm_kwargs.pop("chat_template_kwargs", None)
        explicit_reasoning_settings = (
            "reasoning_parser" in vllm_kwargs or "reasoning_config" in vllm_kwargs
        )
        self._chat_template_kwargs = _resolve_chat_template_kwargs(
            explicit_chat_template_kwargs=explicit_chat_template_kwargs,
            disable_thinking=disable_thinking,
        )

        # Cap max_model_len to the model's max_position_embeddings so that
        # vLLM doesn't reject an overly large context window.
        max_model_len = vllm_kwargs.get("max_model_len")
        if max_model_len is not None:
            try:
                from transformers import AutoConfig

                config = AutoConfig.from_pretrained(model, trust_remote_code=True)
                model_max_pos = getattr(config, "max_position_embeddings", None)
                if model_max_pos is not None and max_model_len > model_max_pos:
                    warnings.warn(
                        f"Capping max_model_len from {max_model_len} to "
                        f"{model_max_pos} (max_position_embeddings) for '{model}'.",
                        stacklevel=2,
                    )
                    vllm_kwargs["max_model_len"] = model_max_pos
            except Exception as e:
                warnings.warn(
                    "Could not validate max_model_len against "
                    f"max_position_embeddings for '{model}': {e}. "
                    "Proceeding without clamping; vLLM may raise if the value is too large.",
                    RuntimeWarning,
                    stacklevel=2,
                )

        if seed is not None:
            vllm_kwargs.setdefault("seed", int(seed))

        self._sampling_params_kwargs = {
            "max_tokens": max_tokens,
            "temperature": (
                VLLM_DEFAULT_TEMPERATURE if temperature is None else float(temperature)
            ),
            "top_p": VLLM_DEFAULT_TOP_P if top_p is None else float(top_p),
        }
        if top_k is not None:
            self._sampling_params_kwargs["top_k"] = int(top_k)
        if seed is not None:
            self._sampling_params_kwargs["seed"] = int(seed)
        self._sampling_params_kwargs.update(sampling_kwargs or {})
        self._top_logprobs = top_logprobs
        if top_logprobs is not None:
            self._sampling_params_kwargs["logprobs"] = int(top_logprobs)
        if thinking_token_budget is not None:
            if max_tokens is not None:
                thinking_token_budget = min(int(thinking_token_budget), int(max_tokens))
            if explicit_reasoning_settings:
                self._sampling_params_kwargs["thinking_token_budget"] = int(
                    thinking_token_budget
                )
            elif is_thinking_model(model):
                reasoning_parser = _default_reasoning_parser_for_model(model)
                assert reasoning_parser is not None  # guarded by is_thinking_model()
                vllm_kwargs.setdefault(
                    "reasoning_config",
                    ReasoningConfig(
                        reasoning_start_str=VLLM_REASONING_START_STR,
                        # Shared forced end marker so vLLM can enforce the
                        # thinking-token budget for offline `LLM.chat()`. The
                        # parser itself still varies by model family (e.g. OLMo
                        # uses `olmo3`) on vLLM's OpenAI server.
                        reasoning_end_str=VLLM_REASONING_END_STR,
                    ),
                )
                vllm_kwargs.setdefault("reasoning_parser", reasoning_parser)
                self._sampling_params_kwargs["thinking_token_budget"] = int(
                    thinking_token_budget
                )
            else:
                warnings.warn(
                    f"Model '{model}' is not in JudgeArena's built-in thinking-model "
                    "defaults (Qwen3/SmolLM3/Olmo-3-7B-Think). Ignoring "
                    "thinking_token_budget unless reasoning_parser or "
                    "reasoning_config is provided explicitly.",
                    stacklevel=2,
                )
        self.sampling_params = SamplingParams(**self._sampling_params_kwargs)

        self.llm = _init_llm_with_retry(
            LLM, model=model, trust_remote_code=True, **vllm_kwargs
        )
        self.tokenizer = self.llm.get_tokenizer()

        # Resolve chat template:
        # 1. Explicit override always wins → use chat() with that template
        # 2. If tokenizer has one, use it → use chat() (pass None to vLLM)
        # 3. No template found → fall back to generate() for base models
        if chat_template:
            self.chat_template = chat_template
            self._use_generate = False
            logger.info("ChatVLLM: using explicit chat template for '%s'", model)
        else:
            if not getattr(self.tokenizer, "chat_template", None):
                warnings.warn(
                    f"Model '{model}' tokenizer does not define a chat template. "
                    f"Falling back to llm.generate() (no chat formatting). "
                    f"Override with --chat_template if this model needs one.",
                    stacklevel=2,
                )
                self.chat_template = None
                self._use_generate = True
                if disable_thinking:
                    warnings.warn(
                        f"Model '{model}' has no chat template, so disable_thinking "
                        "cannot be applied when falling back to llm.generate().",
                        stacklevel=2,
                    )
            else:
                self.chat_template = None  # let vLLM use the tokenizer's own
                self._use_generate = False
                logger.info("ChatVLLM: using tokenizer's chat template for '%s'", model)

    def set_temperature(self, temperature: float) -> None:
        from vllm import SamplingParams

        self._sampling_params_kwargs["temperature"] = float(temperature)
        self.sampling_params = SamplingParams(**self._sampling_params_kwargs)

    def _to_messages(self, input_item) -> list[dict]:
        """Convert LangChain prompt input to OpenAI-style messages."""
        # Map LangChain message types to OpenAI roles
        role_map = {"human": "user", "ai": "assistant", "system": "system"}

        # Handle ChatPromptValue from LangChain
        if hasattr(input_item, "to_messages"):
            lc_messages = input_item.to_messages()
            return [
                {"role": role_map.get(msg.type, msg.type), "content": msg.content}
                for msg in lc_messages
            ]
        # Handle list of tuples like [("system", "..."), ("user", "...")]
        elif (
            isinstance(input_item, list)
            and input_item
            and isinstance(input_item[0], tuple)
        ):
            return [
                {"role": role if role != "human" else "user", "content": content}
                for role, content in input_item
            ]
        # Handle already formatted messages
        elif (
            isinstance(input_item, list)
            and input_item
            and isinstance(input_item[0], dict)
        ):
            return input_item
        # Handle plain string (wrap as user message)
        elif isinstance(input_item, str):
            return [{"role": "user", "content": input_item}]
        else:
            raise ValueError(f"Unsupported input type: {type(input_item)}")

    def _to_raw_text(self, input_item) -> str:
        """Extract raw text from an input item for use with llm.generate()."""
        if isinstance(input_item, str):
            return input_item
        # ChatPromptValue from LangChain
        if hasattr(input_item, "to_string"):
            return input_item.to_string()
        # List of dicts (messages) - concatenate contents
        if (
            isinstance(input_item, list)
            and input_item
            and isinstance(input_item[0], dict)
        ):
            return "\n".join(msg["content"] for msg in input_item)
        raise ValueError(f"Cannot extract raw text from: {type(input_item)}")

    def _run_raw_batch(self, inputs: list):
        """Process a batch of inputs using vllm.LLM.chat() or llm.generate().

        Uses ``llm.chat()`` when a chat template is available (instruct models),
        and ``llm.generate()`` when no template is found (base models).
        """
        if self._use_generate:
            prompts = [self._to_raw_text(inp) for inp in inputs]
            outputs = self.llm.generate(prompts, self.sampling_params)
        else:
            messages_batch = [self._to_messages(inp) for inp in inputs]
            outputs = self.llm.chat(
                messages_batch,
                self.sampling_params,
                add_generation_prompt=True,
                chat_template=self.chat_template,
                chat_template_kwargs=self._chat_template_kwargs,
            )
        return outputs

    def batch(self, inputs: list, **invoke_kwargs) -> list:
        """Return the completion for each input in *inputs*.

        Plain text, or ``InferenceResult`` objects carrying the first token's
        top logprobs when the model was constructed with ``top_logprobs``.
        """
        usage_stage = invoke_kwargs.pop("usage_stage", None)
        outputs = self._run_raw_batch(inputs)
        if self._top_logprobs is None and usage_stage is None:
            return [out.outputs[0].text for out in outputs]
        results = []
        for out in outputs:
            generation = out.outputs[0]
            top = None
            if getattr(generation, "logprobs", None):
                top = {
                    entry.decoded_token: float(entry.logprob)
                    for entry in generation.logprobs[0].values()
                }
            usage = None
            if usage_stage is not None:
                prompt_token_ids = getattr(out, "prompt_token_ids", None)
                output_token_ids = getattr(generation, "token_ids", None)
                input_tokens = (
                    len(prompt_token_ids) if prompt_token_ids is not None else None
                )
                output_tokens = (
                    len(output_token_ids) if output_token_ids is not None else None
                )
                total_tokens = (
                    input_tokens + output_tokens
                    if input_tokens is not None and output_tokens is not None
                    else None
                )
                usage = RequestUsage(
                    stage=usage_stage,
                    model=self.model_path,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=total_tokens,
                )
            results.append(
                InferenceResult(
                    text=generation.text,
                    first_token_top_logprobs=top,
                    usage=usage,
                )
            )
        return results

    def invoke(self, input_item, **invoke_kwargs) -> str:
        """Process a single input."""
        results = self.batch([input_item], **invoke_kwargs)
        return results[0]

    async def ainvoke(self, input_item, **invoke_kwargs):
        """Async version - runs sync version in executor for compatibility."""
        import asyncio

        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(
            None, lambda: self.invoke(input_item, **invoke_kwargs)
        )


class ChatSGLang(ChatVLLM):
    """SGLang offline-engine wrapper with the same interface as ``ChatVLLM``.

    SGLang has no langchain integration, so this wraps ``sglang.Engine``
    directly. Chat templates are applied with the Hugging Face tokenizer
    (explicit ``chat_template`` first, then the tokenizer's own); without one
    the wrapper falls back to plain-text generation, as ``ChatVLLM`` does.
    ``engine_kwargs`` are forwarded to ``sglang.Engine`` (e.g. ``tp_size``,
    ``mem_fraction_static``); ``max_model_len`` maps to ``context_length``.
    """

    def __init__(
        self,
        model: str,
        max_tokens: int = 8192,
        chat_template: str | None = None,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        seed: int | None = None,
        top_logprobs: int | None = None,
        **sglang_kwargs,
    ):
        import sglang
        from transformers import AutoTokenizer

        self.model_path = model
        self.max_tokens = max_tokens
        disable_thinking = bool(sglang_kwargs.pop("disable_thinking", False))
        self._chat_template_kwargs = _resolve_chat_template_kwargs(
            explicit_chat_template_kwargs=sglang_kwargs.pop(
                "chat_template_kwargs", None
            ),
            disable_thinking=disable_thinking,
        )
        if sglang_kwargs.pop("thinking_token_budget", None) is not None:
            warnings.warn(
                "thinking_token_budget is not supported by the SGLang backend; "
                "ignoring it.",
                stacklevel=2,
            )
        max_model_len = sglang_kwargs.pop("max_model_len", None)
        if max_model_len is not None:
            # Dedicated field wins over the engine option, as for vLLM.
            sglang_kwargs["context_length"] = int(max_model_len)
        if seed is not None:
            sglang_kwargs.setdefault("random_seed", int(seed))

        self.sampling_params = {
            "max_new_tokens": max_tokens,
            "temperature": (
                VLLM_DEFAULT_TEMPERATURE if temperature is None else float(temperature)
            ),
            "top_p": VLLM_DEFAULT_TOP_P if top_p is None else float(top_p),
        }
        if top_k is not None:
            self.sampling_params["top_k"] = int(top_k)
        self._top_logprobs = top_logprobs

        sglang_kwargs.setdefault("trust_remote_code", True)
        self.llm = _init_llm_with_retry(
            sglang.Engine, model_path=model, **sglang_kwargs
        )
        # Load the same tokenizer the engine uses so prompts match its template.
        self.tokenizer = AutoTokenizer.from_pretrained(
            sglang_kwargs.get("tokenizer_path") or model,
            revision=sglang_kwargs.get("revision"),
            trust_remote_code=sglang_kwargs["trust_remote_code"],
        )
        self.chat_template = chat_template
        self._use_generate = not (
            chat_template or getattr(self.tokenizer, "chat_template", None)
        )
        if self._use_generate:
            warnings.warn(
                f"Model '{model}' tokenizer does not define a chat template. "
                "Falling back to plain-text generation (no chat formatting). "
                "Override with --chat_template if this model needs one.",
                stacklevel=2,
            )

    def set_temperature(self, temperature: float) -> None:
        self.sampling_params["temperature"] = float(temperature)

    def shutdown(self) -> None:
        """Stop the engine and free its GPU memory (SGLang only does so at exit)."""
        self.llm.shutdown()

    def _to_prompt(self, input_item) -> str:
        if self._use_generate:
            return self._to_raw_text(input_item)
        return self.tokenizer.apply_chat_template(
            self._to_messages(input_item),
            tokenize=False,
            add_generation_prompt=True,
            chat_template=self.chat_template,
            **(self._chat_template_kwargs or {}),
        )

    def batch(self, inputs: list, **invoke_kwargs) -> list:
        """Return text, or ``InferenceResult`` objects like ``ChatVLLM.batch``."""
        usage_stage = invoke_kwargs.pop("usage_stage", None)
        logprob_kwargs = (
            {
                "return_logprob": True,
                "top_logprobs_num": int(self._top_logprobs),
            }
            if self._top_logprobs is not None
            else {}
        )
        outputs = self.llm.generate(
            prompt=[self._to_prompt(inp) for inp in inputs],
            sampling_params=self.sampling_params,
            **logprob_kwargs,
        )
        if self._top_logprobs is None and usage_stage is None:
            return [out["text"] for out in outputs]
        results = []
        for out in outputs:
            meta = out.get("meta_info", {})
            top = None
            # Each position is a list of (logprob, token_id, token_text); the
            # offline engine leaves token_text empty, so decode the id.
            output_top_logprobs = meta.get("output_top_logprobs")
            if self._top_logprobs is not None and output_top_logprobs:
                top = {
                    (
                        token_text
                        if token_text is not None
                        else self.tokenizer.decode([token_id])
                    ): float(logprob)
                    for logprob, token_id, token_text in output_top_logprobs[0]
                }
            usage = None
            if usage_stage is not None:
                input_tokens = meta.get("prompt_tokens")
                output_tokens = meta.get("completion_tokens")
                usage = RequestUsage(
                    stage=usage_stage,
                    model=self.model_path,
                    input_tokens=input_tokens,
                    output_tokens=output_tokens,
                    total_tokens=(
                        input_tokens + output_tokens
                        if input_tokens is not None and output_tokens is not None
                        else None
                    ),
                )
            results.append(
                InferenceResult(
                    text=out["text"], first_token_top_logprobs=top, usage=usage
                )
            )
        return results


def _first_token_top_logprobs(response) -> dict[str, float] | None:
    """Extract first-token top logprobs from a langchain AIMessage, if any."""
    metadata = getattr(response, "response_metadata", None) or {}
    content = (metadata.get("logprobs") or {}).get("content") or []
    if not content:
        return None
    top_logprobs = {
        entry["token"]: float(entry["logprob"])
        for entry in content[0].get("top_logprobs", [])
    }
    return top_logprobs or None


def _optional_number(value, number_type):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = number_type(value)
        if not math.isfinite(float(number)) or number < 0:
            return None
    except (TypeError, ValueError, OverflowError):
        return None
    return number


def _mapping(value) -> Mapping:
    return value if isinstance(value, Mapping) else {}


def _first_present(*values):
    return next((value for value in values if value is not None), None)


def _first_valid_number(number_type, *values):
    for value in values:
        number = _optional_number(value, number_type)
        if number is not None:
            return number
    return None


def _request_usage(
    response,
    *,
    stage: str,
    default_model: str | None,
) -> RequestUsage:
    response_metadata = _mapping(getattr(response, "response_metadata", None))
    raw_usage = _mapping(response_metadata.get("token_usage"))
    standard_usage = _mapping(getattr(response, "usage_metadata", None))
    prompt_details = _mapping(raw_usage.get("prompt_tokens_details"))
    completion_details = _mapping(raw_usage.get("completion_tokens_details"))
    input_details = _mapping(standard_usage.get("input_token_details"))
    output_details = _mapping(standard_usage.get("output_token_details"))

    input_tokens = _first_valid_number(
        int,
        standard_usage.get("input_tokens"),
        raw_usage.get("prompt_tokens"),
    )
    output_tokens = _first_valid_number(
        int,
        standard_usage.get("output_tokens"),
        raw_usage.get("completion_tokens"),
    )
    total_tokens = _first_valid_number(
        int,
        standard_usage.get("total_tokens"),
        raw_usage.get("total_tokens"),
    )
    if total_tokens is None and input_tokens is not None and output_tokens is not None:
        total_tokens = input_tokens + output_tokens

    model = _first_present(
        response_metadata.get("model_name"),
        response_metadata.get("model"),
        default_model,
    )
    return RequestUsage(
        stage=stage,
        model=str(model) if model is not None else None,
        input_tokens=input_tokens,
        output_tokens=output_tokens,
        total_tokens=total_tokens,
        reasoning_tokens=_first_valid_number(
            int,
            output_details.get("reasoning"),
            completion_details.get("reasoning_tokens"),
        ),
        cached_tokens=_first_valid_number(
            int,
            input_details.get("cache_read"),
            prompt_details.get("cached_tokens"),
        ),
        cost_usd=_first_valid_number(
            float,
            raw_usage.get("cost"),
            response_metadata.get("cost"),
        ),
    )


def _model_name(chat_model) -> str | None:
    for attribute in ("model_name", "model", "model_path", "name"):
        value = getattr(chat_model, attribute, None)
        if isinstance(value, str) and value:
            return value
    return None


def _to_inference_result(
    response,
    *,
    stage: str,
    default_model: str | None,
) -> InferenceResult:
    if isinstance(response, InferenceResult):
        if response.usage is not None:
            return response
        return replace(
            response,
            usage=RequestUsage(stage=stage, model=default_model),
        )
    if hasattr(response, "content"):
        return InferenceResult(
            text=response.content,
            first_token_top_logprobs=_first_token_top_logprobs(response),
            usage=_request_usage(
                response,
                stage=stage,
                default_model=default_model,
            ),
        )
    return InferenceResult(
        text=response,
        usage=RequestUsage(stage=stage, model=default_model),
    )


def _usage_invoke_kwargs(chat_model, *, stage: str) -> dict[str, str]:
    return {"usage_stage": stage} if isinstance(chat_model, ChatVLLM) else {}


def _collect_inference_results(
    chat_model, responses, *, stage: str
) -> list[InferenceResult]:
    default_model = _model_name(chat_model)
    results = [
        _to_inference_result(
            response,
            stage=stage,
            default_model=default_model,
        )
        for response in responses
    ]
    request_usage = [result.usage for result in results]
    record_usage(request_usage)

    batch_usage = RunUsage(tuple(request_usage))
    if any(
        request.has_token_usage or request.cost_usd is not None
        for request in request_usage
    ):
        logger.info("Model usage (%s): %s.", stage, batch_usage.format_summary())
    return results


def batch_inference_once(
    chat_model, inputs, *, stage: str = "unspecified", **invoke_kwargs
) -> list:
    """Run one native synchronous batch without changing its public outputs."""
    invoke_kwargs.update(_usage_invoke_kwargs(chat_model, stage=stage))
    responses = chat_model.batch(inputs=inputs, **invoke_kwargs)
    results = _collect_inference_results(chat_model, responses, stage=stage)
    if isinstance(chat_model, ChatVLLM) and chat_model._top_logprobs is not None:
        return responses
    return [result.text for result in results]


def _run_backend_inference(
    chat_model,
    inputs,
    use_tqdm: bool = False,
    return_top_logprobs: bool = False,
    *,
    stage: str = "unspecified",
):
    """Run inference over *inputs*, returning a list of text completions.

    With ``return_top_logprobs=True``, returns ``InferenceResult`` objects
    carrying the first token's top logprobs where the backend provided them.
    ``stage`` labels request usage for the run-level summary.

    Retries on rate-limit/server errors with exponential backoff. The async
    path (``use_tqdm=True``) retries individual calls; the batch path splits
    into ``4**attempt`` chunks on failure.
    """
    invoke_kwargs = {
        # "stop": ["```"],
        # "max_tokens": 100,
        **_usage_invoke_kwargs(chat_model, stage=stage),
    }
    if use_tqdm and not isinstance(chat_model, ChatVLLM):
        # perform inference asynchronously to be able to update tqdm, chat_model.batch does not work as it blocks until
        # all requests are received
        # JUDGEARENA_JUDGE_MAX_CONCURRENCY caps simultaneous in-flight ainvokes
        # (e.g. against OpenRouter). Unset = unbounded, preserving prior behaviour.
        cap = safe_parse_int("JUDGEARENA_JUDGE_MAX_CONCURRENCY")
        cap = cap if cap and cap > 0 else None

        async def process_with_real_progress(chat_model, inputs, pbar):
            sem = asyncio.Semaphore(cap) if cap else None

            async def process_single(input_item, max_retries=5, base_delay=1.0):
                for attempt in range(max_retries):
                    try:
                        result = await chat_model.ainvoke(input_item, **invoke_kwargs)
                        pbar.update(1)
                        return result
                    except Exception as e:
                        if attempt == max_retries - 1 or not _is_retryable_error(e):
                            raise
                        delay = base_delay * (2**attempt)
                        logger.warning(
                            "Retry because of a server error, %d/%d: %s. Waiting %ss...",
                            attempt + 1,
                            max_retries,
                            e,
                            delay,
                        )
                        await asyncio.sleep(delay)

            async def gated(inp):
                if sem is None:
                    return await process_single(inp)
                async with sem:
                    return await process_single(inp)

            # asyncio.gather preserves order (unlike as_completed)
            tasks = [asyncio.create_task(gated(inp)) for inp in inputs]
            try:
                return await asyncio.gather(*tasks)
            finally:
                for task in tasks:
                    if not task.done():
                        task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)

        if not hasattr(_inference_runtime, "worker"):
            _inference_runtime.worker = _ThreadInferenceRuntime()
        with logging_redirect_tqdm(), tqdm(total=len(inputs)) as pbar:
            res = _inference_runtime.worker.runner.run(
                process_with_real_progress(
                    chat_model=chat_model, inputs=inputs, pbar=pbar
                ),
                context=copy_context(),
            )
    else:

        def batch_with_retry(batch_inputs, max_retries=5, base_delay=1.0):
            for attempt in range(max_retries):
                num_chunks = 4**attempt
                chunk_size = max(1, len(batch_inputs) // num_chunks)
                chunks = [
                    batch_inputs[i : i + chunk_size]
                    for i in range(0, len(batch_inputs), chunk_size)
                ]
                try:
                    results = []
                    for chunk in chunks:
                        results.extend(chat_model.batch(inputs=chunk, **invoke_kwargs))
                    return results
                except Exception as e:
                    if attempt == max_retries - 1 or not _is_retryable_error(e):
                        raise
                    delay = base_delay * (2**attempt)
                    next_chunks = 4 ** (attempt + 1)
                    logger.warning(
                        "Retry because of a server error, %d/%d: %s. Waiting %ss, then splitting into %d chunks...",
                        attempt + 1,
                        max_retries,
                        e,
                        delay,
                        next_chunks,
                    )
                    time.sleep(delay)

        res = batch_with_retry(inputs)

    # LangChain chat models return AIMessage objects, barebones models plain
    # strings, and ChatVLLM may return structured InferenceResult objects.
    results = _collect_inference_results(chat_model, res, stage=stage)
    if return_top_logprobs:
        return results
    return [result.text for result in results]


def do_inference(
    chat_model,
    inputs,
    use_tqdm: bool = False,
    return_top_logprobs: bool = False,
    *,
    stage: str = "unspecified",
    cache_row_metadata: list[CacheRowMetadata] | None = None,
):
    """Reuse raw provider outputs and invoke the backend only for cache misses."""
    inputs = list(inputs)
    if not isinstance(chat_model, PreparedModel):
        return _run_backend_inference(
            chat_model,
            inputs,
            use_tqdm,
            return_top_logprobs,
            stage=stage,
        )

    if any(isinstance(item, dict) for item in inputs):
        for item in inputs:
            validate_decision_input(item)
        if chat_model.prepare_input is not None:
            chat_model = chat_model.prepare_input("decision")

    cache = chat_model.cache
    if cache is None or chat_model.descriptor is None:
        return _run_backend_inference(
            chat_model.materialize(),
            inputs,
            use_tqdm,
            return_top_logprobs,
            stage=stage,
        )
    if cache_row_metadata is None or len(cache_row_metadata) != len(inputs):
        raise ValueError("cache_row_metadata must contain one row per inference input.")

    input_mode = chat_model.descriptor["input_mode"]
    input_texts = [canonicalize_model_input(item, input_mode) for item in inputs]
    input_hashes = [input_hash(input_text) for input_text in input_texts]
    try:
        store = cache.open_store(chat_model)
    except _CACHE_OPERATION_ERRORS as exc:
        logger.warning(
            "Cache open failed at %s: %s. Continuing without caching.",
            cache.store_root,
            exc,
        )
        return _run_backend_inference(
            chat_model.materialize(),
            inputs,
            use_tqdm,
            return_top_logprobs,
            stage=stage,
        )

    try:
        try:
            cached_rows = store.query(input_hashes).set_index("input_hash")
        except _CACHE_OPERATION_ERRORS as exc:
            logger.warning(
                "Cache read failed at %s: %s. Continuing without caching.",
                store.db_path,
                exc,
            )
            return _run_backend_inference(
                chat_model.materialize(),
                inputs,
                use_tqdm,
                return_top_logprobs,
                stage=stage,
            )
        results: list[InferenceResult | None] = [
            (
                cache.cached_result(cached_rows.loc[key])
                if key in cached_rows.index
                else None
            )
            for key in input_hashes
        ]
        missing_indices = [
            index for index, result in enumerate(results) if result is None
        ]
        if missing_indices:
            generated = _run_backend_inference(
                chat_model.materialize(),
                [inputs[index] for index in missing_indices],
                use_tqdm,
                True,
                stage=stage,
            )
            for index, result in zip(missing_indices, generated, strict=True):
                results[index] = result
            try:
                cache.save_outputs(
                    store,
                    chat_model,
                    input_texts,
                    generated,
                    cache_row_metadata,
                    missing_indices,
                )
            except _CACHE_OPERATION_ERRORS as exc:
                logger.warning(
                    "Cache write failed at %s: %s. Preserving generated results.",
                    store.db_path,
                    exc,
                )
    finally:
        try:
            store.close()
        except _CACHE_OPERATION_ERRORS as exc:
            logger.warning("Cache close failed at %s: %s.", store.db_path, exc)

    resolved_results = [result for result in results if result is not None]
    if return_top_logprobs:
        return resolved_results
    return [result.text for result in resolved_results]


def _route_sampling_params(
    engine_kwargs: dict,
    *,
    temperature: float | None = None,
    top_p: float | None = None,
    top_k: int | None = None,
    seed: int | None = None,
    supported_fields: set[str] | None = None,
    top_k_via_model_kwargs: bool = False,
    provider: str = "",
) -> dict:
    """Route the cross-backend sampling params onto a provider's constructor kwargs.

    Only params that are explicitly set (not ``None``) are applied.
    ``top_k_via_model_kwargs`` tunnels ``top_k`` through ``model_kwargs`` for
    OpenAI-compatible backends that do not expose it directly. When
    ``supported_fields`` is provided, a param the target class cannot accept
    (and cannot be tunneled) is dropped with a warning rather than being passed
    through and raising at construction time.
    """
    for key, value in (
        ("temperature", temperature),
        ("top_p", top_p),
        ("seed", seed),
        ("top_k", top_k),
    ):
        if value is None:
            continue
        if key == "top_k" and top_k_via_model_kwargs:
            engine_kwargs.setdefault("model_kwargs", {})["top_k"] = value
            continue
        if supported_fields is not None and key not in supported_fields:
            logger.warning(
                "%s backend does not support sampling param %r; dropping it.",
                provider or "This",
                key,
            )
            continue
        engine_kwargs[key] = value
    return engine_kwargs


# Prevent local-engine settings from leaking into hosted provider constructors.
_VLLM_ONLY_KWARGS = (
    "max_model_len",
    "chat_template",
    "language_model_only",
    "gpu_memory_utilization",
    "enforce_eager",
    "tensor_parallel_size",
    "quantization",
    "kv_cache_dtype",
    "reasoning_parser",
    "reasoning_config",
    "trust_remote_code",
)
_REMOTE_ENDPOINTS = {
    "ChatOpenAI": "https://api.openai.com/v1",
    "OpenAI": "https://api.openai.com/v1",
    "OpenRouter": "https://openrouter.ai/api/v1",
    "Together": "https://api.together.xyz/v1/completions",
}


# vLLM-only keys that the SGLang wrapper also understands.
_SGLANG_SHARED_KWARGS = (
    "max_model_len",
    "chat_template",
    "trust_remote_code",
    "quantization",
    "kv_cache_dtype",
)


def _resolve_model_config(
    model: str,
    max_tokens: int | None,
    engine_kwargs: dict,
) -> tuple[str, str, dict, dict]:
    """Resolve shared provider and sampling inputs once."""
    resolved_kwargs = engine_kwargs.copy()
    extras = resolved_kwargs.pop("sampling_kwargs", None) or {}
    resolved_kwargs["max_tokens"] = 8192 if max_tokens is None else max_tokens
    sampling = {
        key: resolved_kwargs.pop(key, None)
        for key in ("temperature", "top_p", "top_k", "seed", "top_logprobs")
    }
    misplaced = extras.keys() & (sampling.keys() | {"max_tokens"})
    if misplaced:
        raise ValueError(f"Set {', '.join(sorted(misplaced))} outside sampling_kwargs.")
    provider, model_name = _split_model_spec(model)
    if extras:
        if provider not in {"VLLM", "OpenRouter"}:
            raise ValueError(
                f"{provider} does not support extra sampling options: {', '.join(sorted(extras))}."
            )
        duplicates = extras.keys() & resolved_kwargs.keys()
        if duplicates:
            raise ValueError(
                f"Sampling option specified twice: {', '.join(sorted(duplicates))}"
            )
        if extras.get("n", 1) != 1:
            raise ValueError("JudgeArena expects one completion per input (n=1).")
        resolved_kwargs["sampling_kwargs"] = extras
    if provider == "OpenRouter":
        body = resolved_kwargs.get("extra_body") or {}
        if body.get("n", 1) != 1 or resolved_kwargs.get("n", 1) != 1:
            raise ValueError("JudgeArena expects one completion per input (n=1).")
        owned = {"model", "messages", "stream", "max_tokens"}
        owned.update(k for k, v in sampling.items() if v is not None)
        if sampling["top_logprobs"] is not None:
            owned.add("logprobs")
        conflicts = (body.keys() & owned) | (
            extras.keys() & (owned | body.keys() | {"provider"})
        )
        if conflicts:
            raise ValueError(
                f"Conflicting OpenRouter request options: {', '.join(sorted(conflicts))}"
            )
    if provider != "VLLM":
        kept = _SGLANG_SHARED_KWARGS if provider == "SGLang" else ()
        for key in _VLLM_ONLY_KWARGS:
            if key not in kept:
                resolved_kwargs.pop(key, None)
    return provider, model_name, resolved_kwargs, sampling


def _resolve_model_endpoint(provider: str, resolved_kwargs: dict) -> str | None:
    if provider == "OpenRouter":
        return _REMOTE_ENDPOINTS[provider]
    for key in ("endpoint", "base_url", "openai_api_base", "together_api_base"):
        if resolved_kwargs.get(key):
            return str(resolved_kwargs[key])
    if provider in {"ChatOpenAI", "OpenAI"}:
        return (
            os.getenv("OPENAI_BASE_URL")
            or os.getenv("OPENAI_API_BASE")
            or _REMOTE_ENDPOINTS[provider]
        )
    return _REMOTE_ENDPOINTS.get(provider)


def prepare_model(
    model: str,
    max_tokens: int | None = None,
    *,
    cache: InferenceCache | None = None,
    input_mode: InputMode | None = None,
    **engine_kwargs,
) -> PreparedModel:
    """Prepare cache identity without constructing the provider backend."""
    provider, model_name, resolved_kwargs, sampling = _resolve_model_config(
        model, max_tokens, engine_kwargs
    )
    if input_mode == "decision":
        resolved_kwargs = _decision_options(provider, resolved_kwargs, sampling)
    descriptor = (
        build_model_descriptor(
            provider,
            model_name,
            {**resolved_kwargs, **sampling},
            endpoint=(
                resolved_kwargs["endpoint"]
                if input_mode == "decision"
                else _resolve_model_endpoint(provider, resolved_kwargs)
            ),
            input_mode=input_mode,
        )
        if cache is not None
        else None
    )
    if cache is not None and descriptor is None:
        logger.warning("Caching is not supported for %s; running uncached.", model)
    factory_kwargs = engine_kwargs.copy()
    return PreparedModel(
        model_spec=model,
        descriptor=descriptor,
        factory=lambda: make_model(
            model,
            max_tokens=max_tokens,
            input_mode=input_mode,
            **factory_kwargs,
        ),
        cache=cache,
        prepare_input=lambda mode: prepare_model(
            model, max_tokens=max_tokens, cache=cache, input_mode=mode, **factory_kwargs
        ),
    )


def _decision_options(provider: str, options: dict, sampling: dict) -> dict:
    if provider in {"VLLM", "SGLang"}:
        raise ValueError(
            f"{provider} in-process decision inference is not supported; use a compatible HTTP server."
        )
    if sampling["top_logprobs"] is not None:
        raise ValueError("Decision probabilities are not token logprobs.")
    options = options.copy()
    options.pop("sampling_kwargs", None)
    options.pop("max_tokens", None)
    if provider == "OpenRouter":
        options.setdefault("endpoint", "https://openrouter.ai/api/alpha/decisions")
        options.setdefault("api_key_env", "OPENROUTER_API_KEY")
    if not options.get("endpoint"):
        raise ValueError(
            f"{provider} decision requests require a compatible HTTP endpoint."
        )
    return options


def make_model(
    model: str,
    max_tokens: int | None = None,
    *,
    input_mode: InputMode | None = None,
    **engine_kwargs,
):
    """Instantiate a model wrapper from a provider/model-name string.

    Args:
        model: Format ``{Provider}/{model_path}``, e.g.
            ``VLLM/meta-llama/Llama-3.3-70B-Instruct``.
        max_tokens: Maximum tokens the model may generate.
        **engine_kwargs: Engine-specific options forwarded to the model wrapper.
            Common keys honoured across backends: ``temperature``, ``top_p``,
            ``top_k``, ``seed``. vLLM-only keys (``max_model_len``,
            ``chat_template``) are stripped before reaching hosted providers.
    """
    model_provider, model_name, engine_kwargs, sampling = _resolve_model_config(
        model, max_tokens, engine_kwargs
    )
    if input_mode == "decision":
        return DecisionsModel(
            model_name, **_decision_options(model_provider, engine_kwargs, sampling)
        )

    top_logprobs = sampling.pop("top_logprobs")
    extras = engine_kwargs.pop("sampling_kwargs", {})

    if model_provider == "Dummy":
        if top_logprobs is not None:
            raise ValueError("Dummy backend does not support top_logprobs.")
        dummy_kwargs = {k: v for k, v in engine_kwargs.items() if v is not None}
        _route_sampling_params(dummy_kwargs, **sampling)
        return DummyModel(model, **dummy_kwargs)

    logger.info("Loading %s(model=%s)", model_provider, model_name)

    # Use our custom ChatVLLM wrapper which properly applies chat templates
    if model_provider == "VLLM":
        engine_kwargs = {k: v for k, v in engine_kwargs.items() if v is not None}
        engine_kwargs["chat_template"] = engine_kwargs.get("chat_template", None)
        _route_sampling_params(engine_kwargs, **sampling)

        return ChatVLLM(
            model=model_name,
            sampling_kwargs=extras,
            top_logprobs=top_logprobs,
            **engine_kwargs,
        )

    if model_provider == "SGLang":
        engine_kwargs = {k: v for k, v in engine_kwargs.items() if v is not None}
        return ChatSGLang(
            model=model_name,
            top_logprobs=top_logprobs,
            **engine_kwargs,
            **{k: v for k, v in sampling.items() if k != "top_logprobs"},
        )

    if model_provider == "OpenRouter":
        # Special case we need to override API url and key
        openai_kwargs = dict(engine_kwargs)
        # ChatOpenAI aliases its max_tokens field to max_completion_tokens,
        # which breaks OpenRouter's require_parameters routing: providers
        # advertise the OpenRouter-native max_tokens parameter instead.
        extra_body = dict(openai_kwargs.pop("extra_body", {}) or {})
        extra_body["max_tokens"] = openai_kwargs.pop("max_tokens")
        extra_body.update(extras)
        if top_logprobs is not None or extras:
            provider = dict(extra_body.get("provider", {}) or {})
            provider["require_parameters"] = True
            extra_body["provider"] = provider
        openai_kwargs["extra_body"] = extra_body
        # OpenAI-compatible chat backends expose temperature/top_p/seed directly
        # but not top_k, which has to be tunneled through model_kwargs.
        _route_sampling_params(
            openai_kwargs,
            **sampling,
            top_k_via_model_kwargs=True,
        )
        if top_logprobs is not None:
            openai_kwargs["logprobs"] = True
            openai_kwargs["top_logprobs"] = int(top_logprobs)
        return ChatOpenAI(
            api_key=os.getenv("OPENROUTER_API_KEY"),
            base_url="https://openrouter.ai/api/v1",
            model=model_name,
            **openai_kwargs,
        )
    else:
        model_classes = [
            LlamaCpp,
            ChatOpenAI,
        ]
        try:
            from langchain_together.llms import Together

            model_classes.append(Together)
        except ImportError as e:
            logger.debug("Optional provider not available: %s", e)
        try:
            from langchain_openai.llms import OpenAI

            model_classes.append(OpenAI)
        except ImportError as e:
            logger.debug("Optional provider not available: %s", e)
        model_cls_dict = {model_cls.__name__: model_cls for model_cls in model_classes}
        if model_provider not in model_cls_dict:
            providers = ["Dummy", "VLLM", "SGLang", "OpenRouter", *model_cls_dict]
            raise ValueError(
                f"Unknown or unavailable model provider {model_provider!r}; "
                f"choose among {providers}."
            )
        model_cls = model_cls_dict[model_provider]
        if model_provider == "LlamaCpp":
            engine_kwargs["model_path"] = model_name
        else:
            engine_kwargs["model"] = model_name

        # Route sampling params against the target class's accepted fields:
        # tunnel top_k via model_kwargs when the class lacks a top_k field,
        # and drop any param the class cannot accept (e.g. Together has no
        # ``seed``) instead of raising at construction time.
        supported_fields = set(getattr(model_cls, "model_fields", {}))
        if top_logprobs is not None:
            if "top_logprobs" in supported_fields:
                engine_kwargs["logprobs"] = True
                engine_kwargs["top_logprobs"] = int(top_logprobs)
            else:
                raise ValueError(
                    f"{model_provider} backend does not support top_logprobs."
                )
        _route_sampling_params(
            engine_kwargs,
            **sampling,
            supported_fields=supported_fields,
            top_k_via_model_kwargs=(
                "top_k" not in supported_fields and "model_kwargs" in supported_fields
            ),
            provider=model_provider,
        )
        return model_cls(**engine_kwargs)
