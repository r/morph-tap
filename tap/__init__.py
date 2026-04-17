"""tap — Morph trace extraction scaffold (CLI)."""

from __future__ import annotations

from tap.extract import extract_pairs
from tap.file_context import extract_file_context, format_prompt_with_context
from tap.promptfoo import (
    build_judge_provider,
    build_ollama_provider,
    generate_promptfoo_config,
    parse_provider,
)

__all__ = [
    "build_judge_provider",
    "build_ollama_provider",
    "extract_file_context",
    "extract_pairs",
    "format_prompt_with_context",
    "generate_promptfoo_config",
    "parse_provider",
]
