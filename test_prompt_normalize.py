"""Tests for prompt normalization and deduplication."""

from __future__ import annotations

from tap.prompt_normalize import (
    deduplicate_pairs,
    normalize_prompt,
)


def test_normalize_strips_outer_whitespace() -> None:
    assert normalize_prompt("  hello  ") == "hello"
    assert normalize_prompt("\nfoo\n") == "foo"


def test_normalize_crlf_to_lf() -> None:
    assert normalize_prompt("a\r\nb") == "a\nb"
    assert normalize_prompt("x\ry") == "x\ny"


def test_normalize_collapses_three_plus_blank_lines() -> None:
    # Three blank lines between a and b → one blank line
    assert normalize_prompt("a\n\n\n\nb") == "a\n\nb"
    assert normalize_prompt("a\n\n\n\n\nb") == "a\n\nb"


def test_normalize_preserves_two_blank_lines() -> None:
    assert normalize_prompt("a\n\n\nb") == "a\n\n\nb"


def test_normalize_preserves_internal_line_spacing() -> None:
    assert normalize_prompt("  spaced  content  ") == "spaced  content"
    assert normalize_prompt("line with  double  spaces") == "line with  double  spaces"


def test_normalize_empty() -> None:
    assert normalize_prompt("") == ""
    assert normalize_prompt("   ") == ""
    assert normalize_prompt("\n\n\n") == ""


def test_normalize_non_str_returns_empty() -> None:
    assert normalize_prompt(None) == ""  # type: ignore[arg-type]


def test_deduplicate_removes_exact_duplicates() -> None:
    pairs = [
        {"prompt": "same", "response": "r1", "timestamp": "t1", "trace_hash": "a"},
        {"prompt": "same", "response": "r2", "timestamp": "t2", "trace_hash": "b"},
    ]
    out, stats = deduplicate_pairs(pairs)
    assert len(out) == 1
    assert out[0]["response"] == "r1"
    assert stats.before == 2
    assert stats.after == 1
    assert stats.removed_duplicates == 1
    assert stats.dropped_empty_normalized == 0


def test_deduplicate_after_normalization() -> None:
    pairs = [
        {"prompt": "  hello  ", "response": "r1", "timestamp": "", "trace_hash": "a"},
        {"prompt": "hello", "response": "r2", "timestamp": "", "trace_hash": "b"},
    ]
    out, stats = deduplicate_pairs(pairs)
    assert len(out) == 1
    assert out[0]["prompt"] == "hello"
    assert out[0]["response"] == "r1"
    assert stats.removed_duplicates == 1


def test_deduplicate_blank_line_equivalence() -> None:
    pairs = [
        {"prompt": "a\n\n\n\nb", "response": "r1", "timestamp": "", "trace_hash": "x"},
        {"prompt": "a\n\nb", "response": "r2", "timestamp": "", "trace_hash": "y"},
    ]
    out, stats = deduplicate_pairs(pairs)
    assert len(out) == 1
    assert out[0]["response"] == "r1"
    assert out[0]["prompt"] == "a\n\nb"
    assert stats.removed_duplicates == 1


def test_deduplicate_keeps_first_occurrence() -> None:
    pairs = [
        {"prompt": "p", "response": "first", "timestamp": "t0", "trace_hash": "z1"},
        {"prompt": "p", "response": "second", "timestamp": "t1", "trace_hash": "z2"},
    ]
    out, _ = deduplicate_pairs(pairs)
    assert out[0]["timestamp"] == "t0"
    assert out[0]["trace_hash"] == "z1"


def test_deduplicate_preserves_non_duplicates() -> None:
    pairs = [
        {"prompt": "one", "response": "a", "timestamp": "", "trace_hash": ""},
        {"prompt": "two", "response": "b", "timestamp": "", "trace_hash": ""},
    ]
    out, stats = deduplicate_pairs(pairs)
    assert len(out) == 2
    assert {p["prompt"] for p in out} == {"one", "two"}
    assert stats.removed_duplicates == 0


def test_deduplicate_empty_input() -> None:
    out, stats = deduplicate_pairs([])
    assert out == []
    assert stats.before == 0
    assert stats.after == 0
    assert stats.removed_duplicates == 0
    assert stats.dropped_empty_normalized == 0


def test_deduplicate_drops_empty_normalized_defensively() -> None:
    pairs = [
        {"prompt": "\n\n\n", "response": "x", "timestamp": "", "trace_hash": ""},
    ]
    out, stats = deduplicate_pairs(pairs)
    assert out == []
    assert stats.dropped_empty_normalized == 1


def test_deduplicate_does_not_mutate_original_dicts() -> None:
    p = {"prompt": "  hi  ", "response": "r", "timestamp": "", "trace_hash": ""}
    deduplicate_pairs([p])
    assert p["prompt"] == "  hi  "
