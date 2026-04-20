"""Tests for prompt preview formatting and printing."""

from __future__ import annotations

import io

from click.testing import CliRunner

from tap.cli import cli
from tap.preview import PREVIEW_BODY_MAX_CHARS, format_preview, preview_pairs


def test_format_preview_includes_trace_timestamp_length() -> None:
    pair = {
        "prompt": "hello world",
        "trace_hash": "abc123deadbeef",
        "timestamp": "2026-04-05T00:03:28Z",
    }
    text = format_preview(pair)
    assert "--- Prompt ---" in text
    assert "Trace: abc123deadbeef" in text
    assert "Time: 2026-04-05T00:03:28Z" in text
    assert "Length: 11 chars" in text
    assert "hello world" in text


def test_format_preview_truncates_long_prompt() -> None:
    body = "x" * (PREVIEW_BODY_MAX_CHARS + 50)
    pair = {"prompt": body, "trace_hash": "t", "timestamp": ""}
    text = format_preview(pair)
    assert "…" in text
    assert f"Length: {len(body)} chars" in text
    # body line is truncated, not full xs
    assert text.count("x") == PREVIEW_BODY_MAX_CHARS


def test_format_preview_preserves_newlines_in_truncated_region() -> None:
    pair = {
        "prompt": "line1\nline2\nline3",
        "trace_hash": "x",
        "timestamp": "t",
    }
    text = format_preview(pair)
    assert "line1\nline2\nline3" in text


def test_format_preview_non_str_prompt_safe() -> None:
    pair = {"prompt": 7, "trace_hash": "z", "timestamp": ""}
    text = format_preview(pair)
    assert "Length: 0 chars" in text


def test_preview_pairs_respects_count() -> None:
    pairs = [
        {"prompt": f"p{i}", "trace_hash": str(i), "timestamp": ""}
        for i in range(5)
    ]
    buf = io.StringIO()
    preview_pairs(pairs, 2, stream=buf)
    out = buf.getvalue()
    assert out.count("--- Prompt ---") == 2
    assert "p0" in out and "p1" in out
    assert "p2" not in out


def test_preview_pairs_fewer_than_count_shows_all() -> None:
    pairs = [{"prompt": "only", "trace_hash": "a", "timestamp": ""}]
    buf = io.StringIO()
    preview_pairs(pairs, 10, stream=buf)
    assert buf.getvalue().count("--- Prompt ---") == 1


def test_preview_pairs_empty_list_message() -> None:
    buf = io.StringIO()
    preview_pairs([], 5, stream=buf)
    assert buf.getvalue().strip() == "No prompts available after filtering"


def test_extract_help_includes_preview_flags() -> None:
    result = CliRunner().invoke(cli, ["extract", "--help"])
    assert result.exit_code == 0
    assert "--preview" in result.output
    assert "--preview-count" in result.output


def test_extract_requires_provider_without_preview() -> None:
    result = CliRunner().invoke(
        cli,
        ["extract", "--output", "/tmp/out.yaml"],
    )
    assert result.exit_code != 0
    assert "provider" in result.output.lower()


def test_format_preview_shows_agentic_sections() -> None:
    pair = {
        "prompt": "Build CLI",
        "trace_hash": "t",
        "timestamp": "",
        "agentic_context": {
            "file_reads": [{"path": "src/a.py", "content": "x = 1"}],
            "tool_outputs": ["Tool call: bash(pytest) — Run tests"],
            "errors": ["SyntaxError: unexpected EOF"],
            "reasoning": ["I will plan first"],
        },
    }
    text = format_preview(pair)
    assert "Mode: agentic" in text
    assert "Files:" in text and "src/a.py" in text
    assert "Tool output:" in text and "pytest" in text
    assert "Errors:" in text and "SyntaxError" in text
    assert "Recent context:" in text


def test_format_preview_no_agentic_section_for_oneshot() -> None:
    pair = {"prompt": "p", "trace_hash": "t", "timestamp": ""}
    text = format_preview(pair)
    assert "Mode: agentic" not in text
    assert "Files:" not in text


def test_oneshot_vs_agentic_preview_differ() -> None:
    base = {"prompt": "Build CLI", "trace_hash": "t", "timestamp": ""}
    oneshot_text = format_preview(dict(base))
    agentic_pair = dict(base)
    agentic_pair["agentic_context"] = {
        "file_reads": [{"path": "m.py", "content": "code"}],
        "tool_outputs": ["Tool call: bash(ls)"],
    }
    agentic_text = format_preview(agentic_pair)
    assert oneshot_text != agentic_text
    assert len(agentic_text) > len(oneshot_text)


def test_extract_requires_output_without_preview() -> None:
    result = CliRunner().invoke(
        cli,
        [
            "extract",
            "--provider",
            "x=http://127.0.0.1:1/v1",
        ],
    )
    assert result.exit_code != 0
    assert "output" in result.output.lower()
