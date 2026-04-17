"""tap — Morph trace extraction scaffold (CLI)."""

from __future__ import annotations

from tap.extract import extract_pairs
from tap.promptfoo import (
    build_judge_provider,
    build_ollama_provider,
    generate_promptfoo_config,
    parse_provider,
)

__all__ = [
    "build_judge_provider",
    "build_ollama_provider",
    "extract_pairs",
    "generate_promptfoo_config",
    "parse_provider",
]
