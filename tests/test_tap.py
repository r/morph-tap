"""Unit tests for tap trace pair extraction and promptfoo export."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from tap import extract_pairs, generate_promptfoo_config, parse_provider
from tap.cli import cli
from tap.morph_adapter import CollectResult
from tap.morph_collect import MorphCollectOutcome
from tap.promptfoo import build_judge_provider, build_ollama_provider

# Helper to build a CollectResult (replaces MorphCollectOutcome in CLI tests)
def _cr(**kwargs):
    defaults = dict(
        run_hashes=[], runs_with_trace=0, traces_loaded=0,
        traces_after_date_filter=0, skipped_runs=0, skipped_traces=0,
        trace_timestamps_utc=[], pairs=[],
    )
    defaults.update(kwargs)
    return CollectResult(**defaults)


def _mock_morph():
    """Context managers to patch MorphClient for CLI tests."""
    return patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True)
from tap.prompt_filter import (
    filter_pairs,
    parse_include_patterns,
    parse_skip_patterns,
    should_skip_prompt,
)
from tap.time_window import (
    is_within_range,
    parse_time_input,
    parse_trace_first_event_ts,
)


def test_single_pair() -> None:
    trace = {
        "type": "trace",
        "events": [
            {
                "id": "p1",
                "seq": 0,
                "ts": "2026-04-05T00:03:28.503421+00:00",
                "kind": "prompt",
                "payload": {"text": "Fix the failing test..."},
            },
            {
                "id": "r1",
                "seq": 1,
                "ts": "2026-04-05T00:03:29+00:00",
                "kind": "response",
                "payload": {"text": "Here's the fix..."},
            },
        ],
    }
    out = extract_pairs(trace, "abc123")
    assert len(out) == 1
    assert out[0] == {
        "prompt": "Fix the failing test...",
        "response": "Here's the fix...",
        "timestamp": "2026-04-05T00:03:28.503421+00:00",
        "trace_hash": "abc123",
    }


def test_multiple_pairs_in_one_trace() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "t0", "payload": {"text": "First"}},
            {"seq": 1, "kind": "response", "payload": {"text": "A"}},
            {"seq": 2, "kind": "prompt", "ts": "t2", "payload": {"text": "Second"}},
            {"seq": 3, "kind": "response", "payload": {"text": "B"}},
        ],
    }
    out = extract_pairs(trace, "h")
    assert [p["prompt"] for p in out] == ["First", "Second"]
    assert [p["response"] for p in out] == ["A", "B"]


def test_prompt_with_no_response_skipped() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "t0", "payload": {"text": "orphan"}},
        ],
    }
    assert extract_pairs(trace, "x") == []


def test_interleaved_tool_call_between_prompt_and_response() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "tp", "payload": {"text": "Do it"}},
            {"seq": 1, "kind": "tool_call", "payload": {"name": "x"}},
            {"seq": 2, "kind": "file_edit", "payload": {}},
            {"seq": 3, "kind": "response", "payload": {"text": "Done"}},
        ],
    }
    out = extract_pairs(trace, "t")
    assert len(out) == 1
    assert out[0]["prompt"] == "Do it"
    assert out[0]["response"] == "Done"


def test_out_of_order_seq_sorted() -> None:
    trace = {
        "events": [
            {"seq": 2, "kind": "response", "payload": {"text": "R1"}},
            {"seq": 0, "kind": "prompt", "ts": "p1", "payload": {"text": "P1"}},
            {"seq": 1, "kind": "tool_call", "payload": {}},
            {"seq": 3, "kind": "prompt", "ts": "p2", "payload": {"text": "P2"}},
            {"seq": 4, "kind": "response", "payload": {"text": "R2"}},
        ],
    }
    out = extract_pairs(trace, "sortme")
    assert [(p["prompt"], p["response"]) for p in out] == [("P1", "R1"), ("P2", "R2")]


def test_missing_payload_text_skips_pair() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "t0", "payload": {}},
            {"seq": 1, "kind": "response", "payload": {"text": "only response text"}},
        ],
    }
    assert extract_pairs(trace, "a") == []

    trace2 = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "t0", "payload": {"text": "ok"}},
            {"seq": 1, "kind": "response", "payload": {}},
        ],
    }
    assert extract_pairs(trace2, "b") == []


def test_empty_trace() -> None:
    assert extract_pairs({"type": "trace", "events": []}, "e") == []
    assert extract_pairs({"type": "trace"}, "e") == []
    assert extract_pairs({}, "e") == []


def test_back_to_back_prompts_only_last_gets_responses() -> None:
    """When two prompts appear with no response between them, the first has no
    response and is skipped.  The second prompt collects all trailing responses."""
    trace = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "a", "payload": {"text": "one"}},
            {"seq": 1, "kind": "prompt", "ts": "b", "payload": {"text": "two"}},
            {"seq": 2, "kind": "response", "payload": {"text": "for one"}},
            {"seq": 3, "kind": "response", "payload": {"text": "for two"}},
        ],
    }
    out = extract_pairs(trace, "m")
    assert len(out) == 1
    assert out[0]["prompt"] == "two"
    assert out[0]["response"] == "for one\n\nfor two"


def test_user_assistant_kinds() -> None:
    """Traces with kind=user / kind=assistant are extracted the same as prompt/response."""
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Fix the bug"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Done, here's the fix"}},
        ],
    }
    out = extract_pairs(trace, "ua")
    assert len(out) == 1
    assert out[0]["prompt"] == "Fix the bug"
    assert out[0]["response"] == "Done, here's the fix"


def test_multi_assistant_concatenated() -> None:
    """Multiple assistant events after a user event are concatenated."""
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Refactor auth"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Part one"}},
            {"seq": 2, "kind": "assistant", "payload": {"text": "Part two"}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "Part three"}},
        ],
    }
    out = extract_pairs(trace, "mc")
    assert len(out) == 1
    assert out[0]["prompt"] == "Refactor auth"
    assert out[0]["response"] == "Part one\n\nPart two\n\nPart three"


def test_multi_assistant_with_interleaved_tool_calls() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Add tests"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Reading files"}},
            {"seq": 2, "kind": "tool_call", "payload": {"name": "read"}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "Here are the tests"}},
        ],
    }
    out = extract_pairs(trace, "it")
    assert len(out) == 1
    assert out[0]["response"] == "Reading files\n\nHere are the tests"


def test_multi_turn_user_assistant() -> None:
    """Multiple user/assistant turns in one trace."""
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "First task"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Done first"}},
            {"seq": 2, "kind": "assistant", "payload": {"text": "Also this"}},
            {"seq": 3, "kind": "user", "ts": "t1", "payload": {"text": "Second task"}},
            {"seq": 4, "kind": "assistant", "payload": {"text": "Done second"}},
        ],
    }
    out = extract_pairs(trace, "mt")
    assert len(out) == 2
    assert out[0]["prompt"] == "First task"
    assert out[0]["response"] == "Done first\n\nAlso this"
    assert out[1]["prompt"] == "Second task"
    assert out[1]["response"] == "Done second"


def test_mixed_prompt_and_user_kinds() -> None:
    """Old prompt/response and new user/assistant can coexist in a trace."""
    trace = {
        "events": [
            {"seq": 0, "kind": "prompt", "ts": "t0", "payload": {"text": "Old style"}},
            {"seq": 1, "kind": "response", "payload": {"text": "Old response"}},
            {"seq": 2, "kind": "user", "ts": "t1", "payload": {"text": "New style"}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "New response"}},
        ],
    }
    out = extract_pairs(trace, "mix")
    assert len(out) == 2
    assert out[0]["prompt"] == "Old style"
    assert out[1]["prompt"] == "New style"


def test_continue_prompt_skipped() -> None:
    """Boilerplate continuation prompts are dropped."""
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Do the work"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Part 1"}},
            {"seq": 2, "kind": "user", "ts": "t1", "payload": {"text": "continue"}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "Part 2"}},
            {"seq": 4, "kind": "user", "ts": "t2", "payload": {"text": "Continue if you have next steps"}},
            {"seq": 5, "kind": "assistant", "payload": {"text": "Part 3"}},
        ],
    }
    out = extract_pairs(trace, "cont")
    assert len(out) == 1
    assert out[0]["prompt"] == "Do the work"
    assert out[0]["response"] == "Part 1"


def test_continue_prompt_variants_skipped() -> None:
    for text in ["continue", "Continue.", "go ahead", "keep going", "proceed", "PROCEED"]:
        trace = {
            "events": [
                {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": text}},
                {"seq": 1, "kind": "assistant", "payload": {"text": "response"}},
            ],
        }
        assert extract_pairs(trace, "cv") == [], f"Should skip: {text!r}"


def test_agent_control_prompt_with_clarification_skipped() -> None:
    """The canonical orchestration prompt is excluded as a non-task."""
    prompt = (
        "Continue if you have next steps, or stop and ask for clarification"
        " if you are unsure how to proceed."
    )
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Do the work"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Part 1"}},
            {"seq": 2, "kind": "user", "ts": "t1", "payload": {"text": prompt}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "Part 2"}},
        ],
    }
    out = extract_pairs(trace, "ac")
    assert len(out) == 1, "Continuation/clarification control prompt must be excluded"
    assert out[0]["prompt"] == "Do the work"


def test_continue_if_variants_skipped() -> None:
    """All 'continue if you have next steps' variants are excluded regardless of suffix."""
    variants = [
        "Continue if you have next steps.",
        "Continue if you have next steps, or stop.",
        "continue if you have next steps or ask for clarification if unsure.",
        "CONTINUE IF YOU HAVE NEXT STEPS, otherwise ask.",
    ]
    for text in variants:
        trace = {
            "events": [
                {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": text}},
                {"seq": 1, "kind": "assistant", "payload": {"text": "response"}},
            ],
        }
        assert extract_pairs(trace, "ci") == [], f"Should skip: {text!r}"


def test_real_task_prompts_not_filtered() -> None:
    """Substantive user prompts are never filtered by the continuation heuristic."""
    real_tasks = [
        "Continue the refactor in utils.py",
        "Add a clarification note to the README",
        "Proceed with caution and explain each step",
        "Keep going with the migration but ask me before touching the DB",
    ]
    for text in real_tasks:
        trace = {
            "events": [
                {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": text}},
                {"seq": 1, "kind": "assistant", "payload": {"text": "Done."}},
            ],
        }
        out = extract_pairs(trace, "rt")
        assert len(out) == 1, f"Real task prompt must not be filtered: {text!r}"


def test_pocket_tasks_workflow_excludes_continuation() -> None:
    """3-prompt pocket-tasks workflow produces 3 extracted pairs, not 4."""
    control_prompt = (
        "Continue if you have next steps, or stop and ask for clarification"
        " if you are unsure how to proceed."
    )
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Task one: add tests"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Added tests."}},
            {"seq": 2, "kind": "user", "ts": "t1", "payload": {"text": control_prompt}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "Moving on."}},
            {"seq": 4, "kind": "user", "ts": "t2", "payload": {"text": "Task two: fix lint"}},
            {"seq": 5, "kind": "assistant", "payload": {"text": "Fixed."}},
            {"seq": 6, "kind": "user", "ts": "t3", "payload": {"text": control_prompt}},
            {"seq": 7, "kind": "assistant", "payload": {"text": "Done."}},
            {"seq": 8, "kind": "user", "ts": "t4", "payload": {"text": "Task three: update docs"}},
            {"seq": 9, "kind": "assistant", "payload": {"text": "Docs updated."}},
        ],
    }
    out = extract_pairs(trace, "pt")
    assert len(out) == 3, f"Expected 3 task prompts, got {len(out)}: {[p['prompt'] for p in out]}"
    assert out[0]["prompt"] == "Task one: add tests"
    assert out[1]["prompt"] == "Task two: fix lint"
    assert out[2]["prompt"] == "Task three: update docs"


def test_empty_assistant_parts_excluded_from_concat() -> None:
    trace = {
        "events": [
            {"seq": 0, "kind": "user", "ts": "t0", "payload": {"text": "Work"}},
            {"seq": 1, "kind": "assistant", "payload": {"text": "Real content"}},
            {"seq": 2, "kind": "assistant", "payload": {"text": ""}},
            {"seq": 3, "kind": "assistant", "payload": {"text": "More content"}},
        ],
    }
    out = extract_pairs(trace, "ec")
    assert len(out) == 1
    assert out[0]["response"] == "Real content\n\nMore content"


def test_multiline_preserved() -> None:
    trace = {
        "events": [
            {
                "seq": 0,
                "kind": "prompt",
                "ts": "t",
                "payload": {"text": "  line1\nline2\n  "},
            },
            {"seq": 1, "kind": "response", "payload": {"text": "a\n\nb"}},
        ],
    }
    out = extract_pairs(trace, "ml")
    assert out[0]["prompt"] == "line1\nline2"
    assert out[0]["response"] == "a\n\nb"


def test_parse_provider_valid() -> None:
    p = parse_provider("qwen3.5=http://127.0.0.1:8080/v1")
    assert p == {
        "id": "openai:chat:qwen3.5",
        "config": {
            "baseURL": "http://127.0.0.1:8080/v1",
            "apiKey": "sk-local",
        },
    }


def test_parse_provider_first_equals_splits_name_and_url() -> None:
    """URL may contain '=' (e.g. query string); only the first '=' separates name."""
    p = parse_provider("x=http://host/path?a=b&c=d")
    assert p["id"] == "openai:chat:x"
    assert p["config"]["baseURL"] == "http://host/path?a=b&c=d"


def test_parse_provider_typed_ollama_and_global_base_url() -> None:
    p = parse_provider("ollama:qwen3-coder:30b", ollama_base_url="http://127.0.0.1:11434")
    assert p == {
        "id": "ollama:chat:qwen3-coder:30b",
        "config": {"apiBaseUrl": "http://127.0.0.1:11434"},
    }


def test_parse_provider_typed_ollama_keeps_exact_model_name() -> None:
    p = parse_provider("ollama:qwen3-coder:30b")
    assert p == "ollama:chat:qwen3-coder:30b"


def test_parse_provider_malformed() -> None:
    with pytest.raises(ValueError, match="ollama:MODEL"):
        parse_provider("no-equals-sign")
    with pytest.raises(ValueError, match="name before"):
        parse_provider("=http://127.0.0.1:8080/v1")
    with pytest.raises(ValueError, match="base URL"):
        parse_provider("onlyname=")


def test_parse_provider_legacy_rejects_non_url_base() -> None:
    """Legacy NAME=BASE_URL rejects values that aren't HTTP(S) URLs."""
    with pytest.raises(ValueError, match="does not look like.*HTTP"):
        parse_provider("qwen=ollama")
    with pytest.raises(ValueError, match="Did you mean 'ollama:qwen'"):
        parse_provider("qwen=ollama")
    with pytest.raises(ValueError, match="does not look like.*HTTP"):
        parse_provider("model=localhost:11434")
    with pytest.raises(ValueError, match="does not look like.*HTTP"):
        parse_provider("model=ftp://host/path")


def test_generate_promptfoo_config_contains_expected_sections() -> None:
    providers = [parse_provider("gemma4=http://127.0.0.1:8081/v1")]
    pairs = [
        {
            "prompt": "Fix the failing test in auth.py",
            "response": "SECRET",
            "timestamp": "2026-04-05T00:03:28Z",
            "trace_hash": "5cb3bef6deadbeef",
        },
        {
            "prompt": "Refactor the cache layer",
            "response": "ALSO_SECRET",
            "timestamp": "2026-04-06T11:22:33Z",
            "trace_hash": "9af1cafe",
        },
    ]
    y = generate_promptfoo_config(pairs, providers)
    assert "Morph trace evaluation" in y
    assert "openai:chat:gemma4" in y
    assert "http://127.0.0.1:8081/v1" in y
    assert "sk-local" in y
    assert "{{prompt}}" in y
    assert "complete, self-contained answer" in y
    assert "Fix the failing test in auth.py" in y
    assert "Refactor the cache layer" in y
    assert "5cb3bef6deadbeef" in y
    assert "9af1cafe" in y
    assert "SECRET" not in y
    assert "ALSO_SECRET" not in y


def test_generate_promptfoo_config_empty_pairs() -> None:
    y = generate_promptfoo_config([], [parse_provider("p=http://127.0.0.1:1/v1")])
    doc = yaml.safe_load(y)
    assert doc["description"] == "Morph trace evaluation"
    assert len(doc["providers"]) == 1
    assert len(doc["prompts"]) == 1
    assert doc["prompts"][0].endswith("{{prompt}}")
    assert "complete, self-contained answer" in doc["prompts"][0]
    assert doc["tests"] == []


def test_extract_help_includes_debug_flag() -> None:
    result = CliRunner().invoke(cli, ["extract", "--help"])
    assert result.exit_code == 0
    assert "--debug" in result.output
    assert "--ollama-model" in result.output
    assert "--ollama-base-url" in result.output
    assert "--judge-provider" in result.output
    assert "--judge-model" in result.output
    assert "--judge-api-key-env" in result.output
    assert "--since" in result.output
    assert "--until" in result.output
    assert "--min-length" in result.output
    assert "--include-patterns" in result.output
    assert "--skip-patterns" in result.output


def test_tap_help_includes_workspace_option() -> None:
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "--workspace" in result.output


def test_summary_accepts_workspace_option(tmp_path) -> None:
    workspace = tmp_path / "repo"
    workspace.mkdir()
    from tap.morph_adapter import CollectResult

    cr = CollectResult(
        run_hashes=[],
        runs_with_trace=0,
        traces_loaded=0,
        traces_after_date_filter=0,
        skipped_runs=0,
        skipped_traces=0,
        trace_timestamps_utc=[],
        pairs=[],
    )
    with patch("tap.morph_adapter.MorphClient.ensure_available", return_value=True), patch(
        "tap.morph_adapter.MorphClient.collect_pairs",
        return_value=cr,
    ):
        result = CliRunner().invoke(
            cli,
            ["--workspace", str(workspace), "summary"],
        )
    assert result.exit_code == 0
    assert "No runs found" in result.output


def test_workspace_option_rejects_missing_dir(tmp_path) -> None:
    missing = tmp_path / "does-not-exist"
    result = CliRunner().invoke(
        cli,
        ["--workspace", str(missing), "summary"],
    )
    assert result.exit_code != 0
    assert "Invalid value for '--workspace'" in result.output


def test_parse_time_input_iso_date() -> None:
    dt = parse_time_input("2026-04-01")
    assert dt == datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)


def test_parse_time_input_iso_datetime_with_timezone() -> None:
    dt = parse_time_input("2026-04-01T12:00:00+00:00")
    assert dt == datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)
    dt_z = parse_time_input("2026-04-01T12:00:00Z")
    assert dt_z == datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)


def test_parse_time_input_naive_interpreted_as_utc() -> None:
    dt = parse_time_input("2026-04-01T12:00:00")
    assert dt.tzinfo == timezone.utc
    assert dt == datetime(2026, 4, 1, 12, 0, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize(
    ("value", "expected_delta"),
    [
        ("7d", timedelta(days=7)),
        ("24h", timedelta(hours=24)),
        ("30m", timedelta(minutes=30)),
    ],
)
def test_parse_time_input_relative(value: str, expected_delta: timedelta) -> None:
    fixed_now = datetime(2026, 4, 5, 12, 0, 0, tzinfo=timezone.utc)
    with patch("tap.time_window.datetime") as mock_dt:
        mock_dt.now.return_value = fixed_now
        got = parse_time_input(value)
    assert got == fixed_now - expected_delta


def test_parse_time_input_invalid_raises() -> None:
    with pytest.raises(ValueError):
        parse_time_input("not-a-time")
    with pytest.raises(ValueError):
        parse_time_input("")
    with pytest.raises(ValueError):
        parse_time_input("   ")


def test_is_within_range_inside() -> None:
    ts = datetime(2026, 4, 3, 12, 0, 0, tzinfo=timezone.utc)
    since = datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
    until = datetime(2026, 4, 5, 23, 59, 59, tzinfo=timezone.utc)
    assert is_within_range(ts, since, until) is True


def test_is_within_range_before_since() -> None:
    ts = datetime(2026, 3, 31, 23, 59, 59, tzinfo=timezone.utc)
    since = datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert is_within_range(ts, since, None) is False


def test_is_within_range_after_until() -> None:
    ts = datetime(2026, 4, 6, 0, 0, 0, tzinfo=timezone.utc)
    until = datetime(2026, 4, 5, 23, 59, 59, tzinfo=timezone.utc)
    assert is_within_range(ts, None, until) is False


def test_is_within_range_boundary_inclusive() -> None:
    since = datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
    until = datetime(2026, 4, 5, 0, 0, 0, tzinfo=timezone.utc)
    assert is_within_range(since, since, until) is True
    assert is_within_range(until, since, until) is True


def test_is_within_range_coerces_naive_to_utc() -> None:
    ts_naive = datetime(2026, 4, 3, 12, 0, 0)
    since = datetime(2026, 4, 1, 0, 0, 0, tzinfo=timezone.utc)
    assert is_within_range(ts_naive, since, None) is True


def test_date_filtering_synthetic_traces() -> None:
    since = parse_time_input("2026-04-02T00:00:00Z")
    until = parse_time_input("2026-04-04T23:59:59+00:00")

    inside = {"events": [{"ts": "2026-04-03T15:00:00+00:00", "kind": "prompt"}]}
    before = {"events": [{"ts": "2026-04-01T00:00:00+00:00", "kind": "prompt"}]}
    after = {"events": [{"ts": "2026-04-10T00:00:00+00:00", "kind": "prompt"}]}
    boundary_low = {"events": [{"ts": "2026-04-02T00:00:00+00:00", "kind": "prompt"}]}
    boundary_high = {"events": [{"ts": "2026-04-04T23:59:59+00:00", "kind": "prompt"}]}

    for trace in (inside, boundary_low, boundary_high):
        t = parse_trace_first_event_ts(trace)
        assert t is not None
        assert is_within_range(t, since, until) is True

    t_before = parse_trace_first_event_ts(before)
    assert t_before is not None
    assert is_within_range(t_before, since, until) is False

    t_after = parse_trace_first_event_ts(after)
    assert t_after is not None
    assert is_within_range(t_after, since, until) is False


def test_parse_trace_first_event_ts_missing_or_invalid() -> None:
    assert parse_trace_first_event_ts({}) is None
    assert parse_trace_first_event_ts({"events": []}) is None
    assert parse_trace_first_event_ts({"events": [{}]}) is None
    assert parse_trace_first_event_ts({"events": [{"ts": "bogus"}]}) is None


def test_extract_invalid_since_exits(tmp_path) -> None:
    out = tmp_path / "out.yaml"
    with _mock_morph(), patch(
        "tap.morph_adapter.MorphClient.list_runs", return_value=[]
    ):
        r = CliRunner().invoke(
            cli,
            [
                "extract",
                "--provider",
                "p=http://127.0.0.1:1/v1",
                "-o",
                str(out),
                "--since",
                "not-a-time",
            ],
        )
    assert r.exit_code == 1
    assert "invalid --since" in r.output


def test_extract_since_after_until_exits(tmp_path) -> None:
    out = tmp_path / "out.yaml"
    with _mock_morph(), patch(
        "tap.morph_adapter.MorphClient.list_runs", return_value=[]
    ):
        r = CliRunner().invoke(
            cli,
            [
                "extract",
                "--provider",
                "p=http://127.0.0.1:1/v1",
                "-o",
                str(out),
                "--since",
                "2026-04-10",
                "--until",
                "2026-04-01",
            ],
        )
    assert r.exit_code == 1
    assert "on or before" in r.output


def test_generate_promptfoo_config_multiline_prompt_roundtrips_yaml() -> None:
    prompt_text = "line1\nline2\n\nline4"
    pairs = [
        {
            "prompt": prompt_text,
            "response": "not in yaml",
            "timestamp": "2026-04-05T00:03:28Z",
            "trace_hash": "abc",
        }
    ]
    y = generate_promptfoo_config(pairs, [parse_provider("m=http://127.0.0.1:9/v1")])
    doc = yaml.safe_load(y)
    assert doc["tests"][0]["vars"]["prompt"] == prompt_text
    assert "not in yaml" not in y


def test_generate_promptfoo_config_wires_prompt_variable_through() -> None:
    """Regression guard: promptfoo must substitute ``{{prompt}}`` with ``vars.prompt``.

    Reproduces the reported failure where eval output showed the literal
    string ``{{prompt}}`` being sent to the model.  The YAML this module
    emits must (a) declare ``{{prompt}}`` in its prompt template, (b) put
    the full prompt text under each test's ``vars.prompt``, and (c) when
    rendered as a Nunjucks-compatible template, produce the actual prompt
    text — not the literal placeholder.
    """
    from tap.promptfoo import _render_prompt_template

    prompt_a = "Fix the bug in auth.py so that logins succeed."
    prompt_b = (
        "Refactor the cache layer to use an LRU policy.\n"
        "Keep the API compatible with the existing callers."
    )
    pairs = [
        {
            "prompt": prompt_a,
            "response": "",
            "timestamp": "2026-04-05T00:03:28Z",
            "trace_hash": "aaaa",
        },
        {
            "prompt": prompt_b,
            "response": "",
            "timestamp": "2026-04-06T00:00:00Z",
            "trace_hash": "bbbb",
        },
    ]
    y = generate_promptfoo_config(
        pairs, [build_ollama_provider("qwen3-coder:30b")]
    )
    doc = yaml.safe_load(y)

    assert isinstance(doc["prompts"], list) and len(doc["prompts"]) == 1
    template = doc["prompts"][0]
    assert "{{prompt}}" in template.replace(" ", ""), (
        f"template must carry the {{{{prompt}}}} placeholder; got {template!r}"
    )

    for idx, expected_prompt in enumerate([prompt_a, prompt_b]):
        test_entry = doc["tests"][idx]
        assert "vars" in test_entry, f"tests[{idx}] missing 'vars'"
        assert "prompt" in test_entry["vars"], (
            f"tests[{idx}].vars missing 'prompt'"
        )
        assert test_entry["vars"]["prompt"] == expected_prompt

        rendered = _render_prompt_template(template, test_entry["vars"])
        assert "{{prompt}}" not in rendered.replace(" ", ""), (
            f"Nunjucks substitution did not replace the placeholder for tests[{idx}]; "
            f"model would receive literal text. rendered={rendered!r}"
        )
        assert expected_prompt in rendered, (
            f"Rendered prompt for tests[{idx}] is missing the expected body."
        )


def test_generate_promptfoo_config_rejects_missing_placeholder(monkeypatch) -> None:
    """Guard: if a code change ever drops ``{{prompt}}`` from the template,
    generation must fail loudly rather than silently shipping a static
    prompt to every provider."""
    import tap.promptfoo as pf

    def _broken_dump(doc, **_kwargs):
        assert isinstance(doc, dict)
        doc = dict(doc)
        doc["prompts"] = ["static text, no placeholder"]
        return yaml.safe_dump(doc, sort_keys=False)

    monkeypatch.setattr(pf.yaml, "dump", _broken_dump)
    with pytest.raises(pf.PromptfooWiringError):
        pf.generate_promptfoo_config(
            [
                {
                    "prompt": "some prompt",
                    "response": "",
                    "timestamp": "2026-04-05T00:03:28Z",
                    "trace_hash": "x",
                }
            ],
            [build_ollama_provider("qwen3-coder:30b")],
        )


@pytest.mark.skipif(
    not __import__("shutil").which("promptfoo"),
    reason="promptfoo CLI not installed",
)
def test_generate_promptfoo_config_end_to_end_substitutes_prompt(tmp_path) -> None:
    """End-to-end: run ``promptfoo eval`` against the echo provider and
    confirm the provider response contains the actual prompt text — i.e.
    Nunjucks substitution really happened and the model did not receive
    the literal ``{{prompt}}``.
    """
    import json
    import os
    import subprocess

    unique = "tap_regression_substitution_sentinel_0197"
    prompt_text = f"Please do the task. {unique}. And verify it works."
    pairs = [
        {
            "prompt": prompt_text,
            "response": "",
            "timestamp": "2026-04-05T00:03:28Z",
            "trace_hash": "rerun",
        }
    ]
    y = generate_promptfoo_config(pairs, ["echo"])
    cfg = tmp_path / "eval.yaml"
    cfg.write_text(y)

    env = os.environ.copy()
    env["PROMPTFOO_DISABLE_TELEMETRY"] = "1"
    output_json = tmp_path / "out.json"
    proc = subprocess.run(
        [
            "promptfoo",
            "eval",
            "-c",
            str(cfg),
            "--no-cache",
            "-o",
            str(output_json),
        ],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, (
        f"promptfoo eval failed: stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )

    data = json.loads(output_json.read_text())
    # promptfoo surfaces (a) the template as ``prompt.label`` — which is
    # allowed to contain literal ``{{prompt}}`` — and (b) the substituted
    # text as ``prompt.raw`` and ``response.output`` (via the echo
    # provider).  The regression guard is specifically: the substituted
    # form must contain the prompt body and MUST NOT contain the literal
    # placeholder.
    results = data.get("results", {}).get("results") or data.get("results", [])
    assert results, f"promptfoo produced no results; data keys={list(data)}"
    first = results[0]
    raw = first.get("prompt", {}).get("raw", "")
    output = first.get("response", {}).get("output", "")
    assert unique in raw, (
        f"Echo provider did not receive the substituted prompt; sentinel "
        f"{unique!r} missing from prompt.raw={raw!r}."
    )
    assert "{{prompt}}" not in raw, (
        f"Literal '{{{{prompt}}}}' appears in prompt.raw — Nunjucks "
        f"substitution did not happen. prompt.raw={raw!r}"
    )
    assert unique in output, (
        f"Echo response does not contain the substituted prompt text; "
        f"substitution did not reach the model. output={output!r}"
    )


def test_build_ollama_provider_default_string_id() -> None:
    assert build_ollama_provider("qwen3-coder:30b") == "ollama:chat:qwen3-coder:30b"


def test_build_judge_provider_defaults_to_gpt_5_4_string() -> None:
    """build_judge_provider returns the documented grader-override
    shape — a plain provider id string.  The api_key_env_var must not
    be baked into the return value; Promptfoo resolves credentials
    from the environment at runtime."""
    judge = build_judge_provider(provider="openai")
    assert judge == "openai:chat:gpt-5.4"
    assert "${" not in judge
    assert "OPENAI_API_KEY" not in judge


def test_extract_accepts_ollama_model_without_provider(tmp_path) -> None:
    out = tmp_path / "out.yaml"
    cr = _cr(
        run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
        traces_after_date_filter=1,
        pairs=[
            {
                "prompt": "Fix the flaky test in auth and explain changes in detail.",
                "response": "Use refresh_token in auth_service and add targeted tests.",
                "timestamp": "2026-04-05T00:03:28Z",
                "trace_hash": "h1",
            }
        ],
    )
    with _mock_morph(), patch(
        "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
    ):
        result = CliRunner().invoke(
            cli,
            [
                "extract",
                "--ollama-model",
                "qwen3-coder:30b",
                "--output",
                str(out),
                "--min-length",
                "1",
            ],
        )
    assert result.exit_code == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["providers"] == ["ollama:chat:qwen3-coder:30b"]


def test_extract_accepts_typed_ollama_provider_spec(tmp_path) -> None:
    out = tmp_path / "out.yaml"
    cr = _cr(
        run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
        traces_after_date_filter=1,
        pairs=[
            {
                "prompt": "Improve CLI option naming and update docs with examples.",
                "response": "Use explicit option names and document the migration path.",
                "timestamp": "2026-04-05T00:03:28Z",
                "trace_hash": "h1",
            }
        ],
    )
    with _mock_morph(), patch(
        "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
    ):
        result = CliRunner().invoke(
            cli,
            [
                "extract",
                "--provider",
                "ollama:qwen3-coder:30b",
                "--output",
                str(out),
                "--min-length",
                "1",
            ],
        )
    assert result.exit_code == 0
    doc = yaml.safe_load(out.read_text())
    assert doc["providers"] == ["ollama:chat:qwen3-coder:30b"]


def test_extract_judge_mode_writes_llm_rubric_and_env_key_note(tmp_path) -> None:
    out = tmp_path / "out.yaml"
    cr = _cr(
        run_hashes=["run1"], runs_with_trace=1, traces_loaded=1,
        traces_after_date_filter=1,
        pairs=[
            {
                "prompt": "Refactor cache invalidation with tests and no behavior regressions.",
                "response": "old response anchor",
                "timestamp": "2026-04-05T00:03:28Z",
                "trace_hash": "h1",
            }
        ],
    )
    with _mock_morph(), patch(
        "tap.morph_adapter.MorphClient.collect_pairs", return_value=cr
    ):
        result = CliRunner().invoke(
            cli,
            [
                "extract",
                "--ollama-model",
                "qwen3-coder:30b",
                "--judge-provider",
                "openai",
                "--judge-model",
                "gpt-5.4",
                "--judge-api-key-env",
                "OPENAI_API_KEY",
                "--output",
                str(out),
                "--min-length",
                "1",
            ],
        )
    assert result.exit_code == 0
    assert "Judge mode enabled" in result.output
    # The CLI still tells the user to export OPENAI_API_KEY — the env
    # var is resolved by promptfoo at runtime, not baked into the YAML.
    assert "${OPENAI_API_KEY}" in result.output
    yaml_text = out.read_text()
    # Critical regression guard: no env-var placeholder leaks into the
    # exported YAML.  The documented grader-override shape for
    # llm-rubric is a plain provider id string.
    assert "${OPENAI_API_KEY}" not in yaml_text
    assert "apiKey" not in yaml_text
    doc = yaml.safe_load(yaml_text)
    assert doc["providers"] == ["ollama:chat:qwen3-coder:30b"]
    assert doc["tests"][0]["assert"][0] == {
        "type": "javascript",
        "value": "output.trim().length >= 200",
    }
    assert doc["tests"][0]["assert"][1]["type"] == "llm-rubric"
    assert doc["tests"][0]["assert"][1]["provider"] == "openai:chat:gpt-5.4"


# --- prompt_filter ---


def test_should_skip_prompt_short() -> None:
    assert should_skip_prompt("short", min_length=50, skip_patterns=[]) is True


def test_should_skip_prompt_long_passes() -> None:
    text = "x" * 60
    assert should_skip_prompt(text, min_length=50, skip_patterns=[]) is False


def test_should_skip_prompt_matches_skip_pattern() -> None:
    text = "Please commit and push these changes when ready. Thanks."
    assert len(text) >= 50
    assert should_skip_prompt(text, min_length=50, skip_patterns=["commit"]) is True


def test_should_skip_prompt_case_insensitive_pattern() -> None:
    text = "We need to FORMAT the codebase before shipping." + "x" * 30
    assert should_skip_prompt(text, min_length=50, skip_patterns=["format"]) is True
    assert should_skip_prompt(text, min_length=50, skip_patterns=["FoRmAt"]) is True


def test_should_skip_prompt_whitespace_only() -> None:
    assert should_skip_prompt("   \n\t  ", min_length=50, skip_patterns=[]) is True


def test_should_skip_prompt_none_or_non_string_like_missing() -> None:
    assert should_skip_prompt(None, min_length=50, skip_patterns=[]) is True


def test_should_skip_prompt_ignores_empty_pattern_entries() -> None:
    text = "x" * 60
    assert should_skip_prompt(text, min_length=50, skip_patterns=["", "  ", "commit"]) is False


def test_parse_skip_patterns_commas_and_whitespace() -> None:
    assert parse_skip_patterns("commit,push,format,lint") == [
        "commit",
        "push",
        "format",
        "lint",
    ]
    assert parse_skip_patterns("commit, push , lint") == ["commit", "push", "lint"]


def test_parse_skip_patterns_empty_string_disables() -> None:
    assert parse_skip_patterns("") == []


def test_parse_include_patterns_multiple_flags_and_csv() -> None:
    assert parse_include_patterns(("Fix,Add", "Refactor", " Improve ")) == [
        "Fix",
        "Add",
        "Refactor",
        "Improve",
    ]


def test_parse_skip_patterns_ignores_empty_segments() -> None:
    assert parse_skip_patterns("a,,b, ,c") == ["a", "b", "c"]


def test_filter_pairs_mixed_set_and_counts() -> None:
    long_ok = "refactor the auth flow to support refresh token rotation" + "x" * 5
    long_commit = "commit and push these changes please" + "y" * 20
    pairs = [
        {"prompt": "tiny", "response": "a"},
        {"prompt": "   ", "response": "b"},
        {"prompt": long_ok, "response": "ok"},
        {"prompt": long_commit, "response": "c"},
        {"prompt": None, "response": "d"},
    ]
    out, stats = filter_pairs(pairs, min_length=50, skip_patterns=["commit", "push"])
    assert [p["prompt"] for p in out] == [long_ok]
    assert stats.total == 5
    assert stats.remaining == 1
    assert stats.skipped_length == 3
    assert stats.skipped_pattern == 1


def test_filter_pairs_skip_patterns_disabled_empty_list() -> None:
    long_text = "x" * 55
    pairs = [
        {"prompt": "please commit now " + "z" * 40, "response": "1"},
        {"prompt": long_text, "response": "2"},
    ]
    out, stats = filter_pairs(pairs, min_length=50, skip_patterns=[])
    assert len(out) == 2
    assert stats.skipped_length == 0
    assert stats.skipped_pattern == 0
    assert stats.remaining == 2


def test_filter_pairs_first_reason_length_before_pattern() -> None:
    """Short prompt with a skip substring counts as length, not pattern."""
    pairs = [{"prompt": "commit", "response": "x"}]
    out, stats = filter_pairs(pairs, min_length=50, skip_patterns=["commit"])
    assert out == []
    assert stats.skipped_length == 1
    assert stats.skipped_pattern == 0


def test_filter_pairs_include_only() -> None:
    pairs = [
        {"prompt": "Fix flaky tests in auth", "response": "1"},
        {"prompt": "Refactor cache invalidation", "response": "2"},
        {"prompt": "Investigate deployment logs", "response": "3"},
    ]
    out, stats = filter_pairs(
        pairs,
        min_length=1,
        skip_patterns=[],
        include_patterns=["fix", "refactor"],
    )
    assert [p["prompt"] for p in out] == [
        "Fix flaky tests in auth",
        "Refactor cache invalidation",
    ]
    assert stats.total == 3
    assert stats.remaining == 2
    assert stats.skipped_include == 1
    assert stats.skipped_pattern == 0
    assert stats.skipped_length == 0


def test_filter_pairs_skip_only() -> None:
    pairs = [
        {"prompt": "Fix flaky tests in auth", "response": "1"},
        {"prompt": "Commit and push this change", "response": "2"},
        {"prompt": "Improve telemetry docs", "response": "3"},
    ]
    out, stats = filter_pairs(
        pairs,
        min_length=1,
        skip_patterns=["commit", "push"],
    )
    assert [p["prompt"] for p in out] == [
        "Fix flaky tests in auth",
        "Improve telemetry docs",
    ]
    assert stats.total == 3
    assert stats.remaining == 2
    assert stats.skipped_pattern == 1
    assert stats.skipped_include == 0
    assert stats.skipped_length == 0


def test_filter_pairs_include_then_skip_combined() -> None:
    pairs = [
        {"prompt": "Fix flaky tests in auth", "response": "1"},
        {"prompt": "Refactor service internals", "response": "2"},
        {"prompt": "Refactor then commit changes", "response": "3"},
        {"prompt": "Improve docs", "response": "4"},
    ]
    out, stats = filter_pairs(
        pairs,
        min_length=1,
        skip_patterns=["commit"],
        include_patterns=["fix", "refactor"],
    )
    assert [p["prompt"] for p in out] == [
        "Fix flaky tests in auth",
        "Refactor service internals",
    ]
    assert stats.total == 4
    assert stats.remaining == 2
    assert stats.skipped_include == 1
    assert stats.skipped_pattern == 1
    assert stats.skipped_length == 0


def test_filter_pairs_include_no_matches() -> None:
    pairs = [
        {"prompt": "Investigate deployment logs", "response": "1"},
        {"prompt": "Write release notes", "response": "2"},
    ]
    out, stats = filter_pairs(
        pairs,
        min_length=1,
        skip_patterns=[],
        include_patterns=["fix", "refactor"],
    )
    assert out == []
    assert stats.total == 2
    assert stats.remaining == 0
    assert stats.skipped_include == 2
    assert stats.skipped_pattern == 0
    assert stats.skipped_length == 0
