"""tap — Morph trace extraction scaffold (CLI)."""

from __future__ import annotations

__version__ = "0.1.0"

from tap.extract import extract_pairs
from tap.file_context import (
    enrich_pairs_with_file_context,
    extract_file_context,
    extract_file_paths_from_text,
    format_prompt_with_context,
)
from tap.morph_adapter import CollectResult, MorphClient, Turn
from tap.promptfoo import (
    DIFF_OUTPUT_INSTRUCTION,
    PromptfooWiringError,
    build_judge_provider,
    build_ollama_provider,
    generate_promptfoo_config,
    parse_provider,
)
from tap.replay import (
    AGENTIC_PREFIX,
    extract_agentic_context,
    format_agentic_prompt,
)

__all__ = [
    "AGENTIC_PREFIX",
    "CollectResult",
    "DIFF_OUTPUT_INSTRUCTION",
    "MorphClient",
    "PromptfooWiringError",
    "Turn",
    "build_judge_provider",
    "build_ollama_provider",
    "enrich_pairs_with_file_context",
    "extract_agentic_context",
    "extract_file_context",
    "extract_file_paths_from_text",
    "extract_pairs",
    "format_agentic_prompt",
    "format_prompt_with_context",
    "generate_promptfoo_config",
    "parse_provider",
]
