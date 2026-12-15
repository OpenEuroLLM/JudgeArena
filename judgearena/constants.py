"""Saved format versions and shared inference defaults."""

from __future__ import annotations

GENERATION_SCHEMA_VERSION = 1
RELEASE_SCHEMA_VERSION = 1
REPORT_SCHEMA_VERSION = "2"
METADATA_SCHEMA_VERSION = "judgearena-run-metadata/v1"
INFERENCE_CACHE_SCHEMA_VERSION = "judgearena-inference-cache/v1"

# vLLM reasoning markers shared by the inference layer (judgearena.models) and
# the reasoning-tag stripping in judgearena.utils.text.
VLLM_REASONING_START_STR = "<think>"
VLLM_REASONING_END_STR = (
    "I have to give the solution based on the thinking directly now.</think>"
)

VLLM_DEFAULT_TEMPERATURE = 0.6
VLLM_DEFAULT_TOP_P = 0.95
