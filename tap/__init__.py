"""tap — Morph trace extraction scaffold (CLI)."""

from __future__ import annotations

from tap.extract import extract_pairs
from tap.promptfoo import generate_promptfoo_config, parse_provider

__all__ = [
    "extract_pairs",
    "generate_promptfoo_config",
    "parse_provider",
]
