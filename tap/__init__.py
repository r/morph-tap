"""tap — Morph trace extraction scaffold (CLI)."""

from __future__ import annotations

from tap.extract import extract_pairs
from tap.file_context import (
    enrich_pairs_with_file_context,
    extract_file_context,
    extract_file_paths_from_text,
    format_prompt_with_context,
)
from tap.promptfoo import (
    DIFF_OUTPUT_INSTRUCTION,
    build_judge_provider,
    build_ollama_provider,
    generate_promptfoo_config,
    parse_provider,
)

__all__ = [
    "DIFF_OUTPUT_INSTRUCTION",
    "build_judge_provider",
    "build_ollama_provider",
    "enrich_pairs_with_file_context",
    "extract_file_context",
    "extract_file_paths_from_text",
    "extract_pairs",
    "format_prompt_with_context",
    "generate_promptfoo_config",
    "parse_provider",
]
