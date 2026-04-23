"""Signal/noise filter tests for agentic replay context.

Covers:
- noise-path filtering (node_modules, .opencode, .git, glob patterns, ...)
- self-referential file_read content (content == path)
- low-signal tool outputs ("(no output)", "Wrote file successfully.", ...)
- node_modules-dominated glob/grep dumps
- tool-output signal scoring (errors / test output promoted)
- reasoning deduplication
- edit-supersedes-read on same path
- compact prompt output size
"""

from __future__ import annotations

from tap.extract import extract_pairs
from tap.morph_adapter import (
    _dedupe_reasoning,
    _extract_agentic_context_from_events,
    _has_multiple_noise_paths,
    _is_directory_listing,
    _is_dominated_by_noise_paths,
    _is_low_signal_tool_output,
    _is_noise_path,
    _is_pytest_warning_noise,
    _is_self_referential_content,
    _is_summary_reasoning,
    _reasoning_signal_score,
    _tool_output_signal_score,
)
from tap.replay import format_agentic_prompt


# ---------------------------------------------------------------------------
# Unit tests: individual heuristics
# ---------------------------------------------------------------------------


class TestNoisePathFilter:

    def test_node_modules_excluded(self):
        assert _is_noise_path("/abs/.opencode/node_modules/zod/index.d.ts")
        assert _is_noise_path("./project/node_modules/foo.js")

    def test_opencode_excluded(self):
        assert _is_noise_path("/proj/.opencode/settings.json")

    def test_vcs_and_caches_excluded(self):
        assert _is_noise_path("/repo/.git/HEAD")
        assert _is_noise_path("/repo/.venv/lib/python3.11/site-packages/x.py")
        assert _is_noise_path("/repo/.ruff_cache/0.1.0/x.json")
        assert _is_noise_path("/repo/.pytest_cache/v/cache/lastfailed")
        assert _is_noise_path("/repo/foo/__pycache__/x.cpython-311.pyc")
        assert _is_noise_path("/repo/dist/bundle.js")
        assert _is_noise_path("/repo/build/output.o")

    def test_glob_patterns_excluded(self):
        assert _is_noise_path("**/*.ts")
        assert _is_noise_path("src/**/*.py")
        assert _is_noise_path("?.py")

    def test_real_source_file_kept(self):
        assert not _is_noise_path("/repo/src/main.py")
        assert not _is_noise_path("pocket_tasks/__main__.py")
        assert not _is_noise_path("tests/test_thing.py")

    def test_morph_instrumentation_excluded(self):
        assert _is_noise_path(
            "/proj/.morph/hooks/logs/opencode-plugin.log"
        )
        assert _is_noise_path("/proj/.morph/traces/abc.json")
        assert _is_noise_path("/proj/.morph/runs/xyz.json")
        assert _is_noise_path("/proj/.morph/rubric_cache/h.txt")

    def test_empty_path_excluded(self):
        assert _is_noise_path("")
        assert _is_noise_path("   ")


class TestSelfReferentialContent:

    def test_exact_match_is_self_referential(self):
        assert _is_self_referential_content("src/main.py", "src/main.py")
        assert _is_self_referential_content("/abs/path", "/abs/path\n")

    def test_empty_content_is_self_referential(self):
        assert _is_self_referential_content("src/main.py", "")

    def test_real_content_is_not(self):
        assert not _is_self_referential_content(
            "src/main.py", "def main():\n    pass\n"
        )

    def test_short_content_substring_is_not_self_referential(self):
        """Regression: content 'early' must not be flagged for path 'early.py'."""
        assert not _is_self_referential_content("early.py", "early")
        assert not _is_self_referential_content("mod.py", "x=1")


class TestLowSignalToolOutput:

    def test_drops_no_output(self):
        assert _is_low_signal_tool_output("Tool output (bash): (no output)")

    def test_drops_wrote_file_successfully(self):
        assert _is_low_signal_tool_output("Tool output (write): Wrote file successfully.")

    def test_drops_edit_applied_successfully(self):
        assert _is_low_signal_tool_output("Tool output (edit): Edit applied successfully.")

    def test_drops_wrapped_file_dump(self):
        dump = (
            "Tool output (read): <path>/src/x.py</path>\n"
            "<type>file</type>\n<content>\n1: import os\n</content>"
        )
        assert _is_low_signal_tool_output(dump)

    def test_keeps_real_output(self):
        assert not _is_low_signal_tool_output("Tool output (bash): 3 passed, 0 failed")
        assert not _is_low_signal_tool_output(
            "Tool output (bash): AssertionError: x != y"
        )


class TestDirectoryListingFilter:

    def test_ls_la_style_detected(self):
        out = (
            "total 16\n"
            "drwxr-xr-x   8 raffi  staff   256 Apr 18 11:01 .\n"
            "drwxr-xr-x  69 raffi  staff  2208 Apr 18 11:00 ..\n"
            "-rw-r--r--   1 raffi  staff  1953 Apr 18 11:00 AGENTS.md\n"
        )
        assert _is_directory_listing(out)

    def test_permission_lines_alone_detected(self):
        out = (
            "drwxr-xr-x foo\n"
            "-rw-r--r-- bar\n"
        )
        assert _is_directory_listing(out)

    def test_plain_text_not_a_listing(self):
        assert not _is_directory_listing("3 passed, 0 failed")
        assert not _is_directory_listing("AssertionError: x != y")


class TestMultipleNoisePaths:

    def test_two_node_modules_references_caught(self):
        out = (
            "Found 20 matches\n"
            "/proj/.opencode/node_modules/a.ts:\n"
            "  Line 1: code\n"
            "\n"
            "/proj/.opencode/node_modules/b.ts:\n"
            "  Line 2: code\n"
        )
        assert _has_multiple_noise_paths(out)

    def test_single_incidental_mention_not_caught(self):
        """An error that mentions node_modules once (e.g. a stacktrace frame)
        must still be preserved — it could be the actual signal."""
        out = "ImportError at /proj/node_modules/foo/index.js: line 42"
        assert not _has_multiple_noise_paths(out)


class TestNoiseDominatedOutput:

    def test_node_modules_glob_dump_is_dominated(self):
        output = (
            "/proj/.opencode/node_modules/a.d.ts\n"
            "/proj/.opencode/node_modules/b.d.ts\n"
            "/proj/.opencode/node_modules/c.d.ts\n"
            "/proj/.opencode/node_modules/d.d.ts\n"
            "/proj/src/x.py\n"
        )
        assert _is_dominated_by_noise_paths(output)

    def test_mostly_real_output_is_not_dominated(self):
        output = (
            "/proj/src/a.py\n"
            "/proj/src/b.py\n"
            "/proj/src/c.py\n"
            "/proj/.opencode/node_modules/x.d.ts\n"
        )
        assert not _is_dominated_by_noise_paths(output)

    def test_small_output_not_considered_dominated(self):
        output = "/proj/.opencode/node_modules/x.d.ts\n/proj/src/a.py\n"
        assert not _is_dominated_by_noise_paths(output)


class TestToolOutputScoring:

    def test_error_output_scores_high(self):
        err = "Tool output (bash): AssertionError: expected 3 got 2"
        plain = "Tool output (bash): done"
        assert _tool_output_signal_score(err) > _tool_output_signal_score(plain)

    def test_test_result_scores_above_plain(self):
        test = "Tool output (bash): 3 passed, 1 failed"
        plain = "Tool output (bash): done"
        assert _tool_output_signal_score(test) > _tool_output_signal_score(plain)

    def test_tool_call_without_result_scores_low(self):
        call = "Tool call: bash(ls)"
        result = "Tool output (bash): listed 5 files"
        assert _tool_output_signal_score(call) < _tool_output_signal_score(result)


class TestReasoningDedupe:

    def test_near_duplicates_collapsed(self):
        items = [
            "I need to first explore the codebase.",
            "Need to explore the codebase.",
            "Let me explore the codebase.",
        ]
        out = _dedupe_reasoning(items)
        assert len(out) == 1

    def test_distinct_items_preserved(self):
        items = [
            "I need to read the main CLI file.",
            "I'll run the tests to see what fails.",
            "Now let me write a fix for the bug.",
        ]
        out = _dedupe_reasoning(items)
        assert len(out) == 3

    def test_empty_input(self):
        assert _dedupe_reasoning([]) == []


# ---------------------------------------------------------------------------
# Integration: extraction output no longer contains noise
# ---------------------------------------------------------------------------


def _noisy_trace() -> dict:
    """Trace that mimics the real pocket-tasks bug-fix run: glob of
    node_modules, duplicate <path><content> dumps, trivial tool confirmations,
    repeated near-identical reasoning, and a glob masquerading as a file."""
    return {
        "events": [
            {"seq": 0, "kind": "user", "ts": "2026-04-18T18:09:16Z",
             "payload": {"text": "Fix the bug in the `list` command."}},
            {"seq": 1, "kind": "reasoning",
             "payload": {"text": "I need to find the bug first."}},
            {"seq": 2, "kind": "reasoning",
             "payload": {"text": "Need to find the bug first."}},
            {"seq": 3, "kind": "file_read", "payload": {
                "path": "**/*.ts", "content": "**/*.ts"}},
            {"seq": 4, "kind": "file_read", "payload": {
                "path": "/proj/.opencode/node_modules/zod/x.d.ts",
                "content": "declare module zod;"}},
            {"seq": 5, "kind": "file_read", "payload": {
                "path": "/proj/pocket_tasks/__main__.py",
                "content": "def list_tasks(args):\n    pass\n"}},
            {"seq": 6, "kind": "tool_call", "payload": {
                "name": "glob", "input": '{"pattern":"**/*.ts"}'}},
            {"seq": 7, "kind": "tool_result", "payload": {
                "name": "glob",
                "text": ("/proj/.opencode/node_modules/a.d.ts\n"
                         "/proj/.opencode/node_modules/b.d.ts\n"
                         "/proj/.opencode/node_modules/c.d.ts\n"
                         "/proj/.opencode/node_modules/d.d.ts\n"
                         "/proj/.opencode/node_modules/e.d.ts")}},
            {"seq": 8, "kind": "tool_call", "payload": {
                "name": "write", "input": '{"path":"/proj/x.py"}'}},
            {"seq": 9, "kind": "tool_result", "payload": {
                "name": "write", "text": "Wrote file successfully."}},
            {"seq": 10, "kind": "tool_call", "payload": {
                "name": "edit", "input": '{"path":"/proj/x.py"}'}},
            {"seq": 11, "kind": "tool_result", "payload": {
                "name": "edit", "text": "Edit applied successfully."}},
            {"seq": 12, "kind": "tool_call", "payload": {
                "name": "read", "input": '{"path":"/proj/pocket_tasks/__main__.py"}'}},
            {"seq": 13, "kind": "tool_result", "payload": {
                "name": "read",
                "text": ("<path>/proj/pocket_tasks/__main__.py</path>\n"
                         "<type>file</type>\n<content>\n"
                         "1: def list_tasks(args):\n"
                         "</content>")}},
            {"seq": 14, "kind": "tool_call", "payload": {
                "name": "bash", "input": '{"command":"pytest"}'}},
            {"seq": 15, "kind": "tool_result", "payload": {
                "name": "bash",
                "text": "FAILED test_list_returns_empty - AssertionError"}},
            {"seq": 16, "kind": "file_edit", "payload": {
                "path": "/proj/pocket_tasks/__main__.py",
                "new_content": "def list_tasks(args):\n    for t in load_tasks():\n        print(t)\n"}},
            {"seq": 17, "kind": "assistant",
             "payload": {"text": "Fixed the bug: removed the early `return`."}},
        ],
    }


def _morph_hook_log_trace() -> dict:
    """Trace mimicking the real pocket-tasks recording where the OpenCode
    hook plugin tails its own log file and emits ``file_edit`` events whose
    only content field is the path itself.  The bug was that these leaked
    into replay prompts as ``Starting code (from recorded edit region)`` —
    with the log path rendered verbatim as the "source code".

    There is ALSO a genuine source-code edit to ensure the real file wins.
    """
    return {
        "events": [
            {"seq": 0, "kind": "user", "ts": "2026-04-22T19:02:42Z",
             "payload": {"text": "Fix the bug in the `list` command."}},
            # The OpenCode hook plugin's self-log — recorded as file_edit
            # with only ``text`` = path; no oldString/newString, no real
            # content.  Appears many times in the real trace.
            *[
                {"seq": i, "kind": "file_edit", "payload": {
                    "path": "/proj/.morph/hooks/logs/opencode-plugin.log",
                    "text": "/proj/.morph/hooks/logs/opencode-plugin.log",
                }}
                for i in range(1, 6)
            ],
            {"seq": 6, "kind": "file_edit", "payload": {
                "path": "/proj/pocket_tasks/__main__.py",
                "input": (
                    '{"filePath":"/proj/pocket_tasks/__main__.py",'
                    '"oldString":"def list_tasks(args):\\n    for t in tasks:\\n        print(t)",'
                    '"newString":"def list_tasks(args):\\n    return\\n    for t in tasks:\\n        print(t)"}'
                ),
            }},
            {"seq": 7, "kind": "assistant",
             "payload": {"text": "Introduced the early return."}},
        ],
    }


class TestMorphHookLogTrace:

    def test_morph_log_path_never_reaches_agentic_context(self):
        ctx = _extract_agentic_context_from_events(
            _morph_hook_log_trace()["events"],
            turn_start=0, prev_turn_start=None,
        )
        paths = [fr["path"] for fr in ctx.get("file_reads", [])]
        paths += [fe["path"] for fe in ctx.get("file_edits", [])]
        for p in paths:
            assert ".morph/" not in p, f"morph path leaked: {p}"
        assert "/proj/pocket_tasks/__main__.py" in paths

    def test_self_referential_edit_content_never_rendered(self):
        """Even if a path is NOT in the noise list, a file_edit whose only
        content field is the path itself must not be registered — otherwise
        the path string appears verbatim as 'starting code' in the replay
        prompt."""
        events = [
            {"seq": 0, "kind": "user",
             "payload": {"text": "Fix the list command."}},
            {"seq": 1, "kind": "file_edit", "payload": {
                "path": "/proj/src/app.log",
                "text": "/proj/src/app.log",
            }},
            {"seq": 2, "kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        edit_paths = [fe["path"] for fe in ctx.get("file_edits", [])]
        assert "/proj/src/app.log" not in edit_paths

    def test_prompt_omits_morph_hook_log(self):
        pairs = extract_pairs(
            _morph_hook_log_trace(), "h", replay_mode="agentic"
        )
        assert len(pairs) == 1
        rendered = format_agentic_prompt(
            pairs[0]["prompt"], pairs[0]["agentic_context"],
        )
        assert ".morph/hooks/logs/opencode-plugin.log" not in rendered
        assert "pocket_tasks/__main__.py" in rendered


class TestNoisyTraceEndToEnd:

    def test_noise_paths_excluded_from_files(self):
        ctx = _extract_agentic_context_from_events(
            _noisy_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        paths = [fr["path"] for fr in ctx.get("file_reads", [])]
        paths += [fe["path"] for fe in ctx.get("file_edits", [])]
        for p in paths:
            assert "node_modules" not in p
            assert ".opencode" not in p
            assert "*" not in p

    def test_pre_edit_read_content_preferred_over_edit_new_content(self):
        """For a "fix bug" turn the replay prompt must show the PRE-edit
        file state (the buggy code the model should fix), not the post-edit
        ``new_content`` which is the agent's already-applied solution.
        Noise paths and glob dumps must still be excluded."""
        ctx = _extract_agentic_context_from_events(
            _noisy_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        read_paths = [fr["path"] for fr in ctx.get("file_reads", [])]
        edit_paths = [fe["path"] for fe in ctx.get("file_edits", [])]
        assert "/proj/pocket_tasks/__main__.py" in read_paths
        assert "/proj/pocket_tasks/__main__.py" not in edit_paths
        snippet = next(
            fr["content"] for fr in ctx["file_reads"]
            if fr["path"] == "/proj/pocket_tasks/__main__.py"
        )
        # Pre-edit content is what was stashed at event seq 5.
        assert "pass" in snippet
        # The post-edit solution must NOT leak into the replay.
        assert "for t in load_tasks()" not in snippet

    def test_low_signal_tool_outputs_dropped(self):
        ctx = _extract_agentic_context_from_events(
            _noisy_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        tools_joined = "\n".join(ctx.get("tool_outputs", []))
        assert "Wrote file successfully" not in tools_joined
        assert "Edit applied successfully" not in tools_joined
        assert "<path>" not in tools_joined

    def test_node_modules_dominated_dump_dropped(self):
        ctx = _extract_agentic_context_from_events(
            _noisy_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        tools_joined = "\n".join(ctx.get("tool_outputs", []))
        assert "node_modules" not in tools_joined

    def test_error_output_preferred(self):
        ctx = _extract_agentic_context_from_events(
            _noisy_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        tools_joined = "\n".join(ctx.get("tool_outputs", []))
        assert "FAILED" in tools_joined or "AssertionError" in tools_joined

    def test_reasoning_deduplicated(self):
        ctx = _extract_agentic_context_from_events(
            _noisy_trace()["events"], turn_start=0, prev_turn_start=None,
        )
        reasoning = ctx.get("reasoning", [])
        assert len(reasoning) == 1

    def test_prompt_is_compact(self):
        """The rendered agentic prompt for the noisy trace must be much
        shorter than the raw trace while still carrying grounding signal."""
        pairs = extract_pairs(_noisy_trace(), "h", replay_mode="agentic")
        assert len(pairs) == 1
        agentic_prompt = format_agentic_prompt(
            pairs[0]["prompt"], pairs[0]["agentic_context"],
        )
        assert len(agentic_prompt) < 4_000, f"prompt too long: {len(agentic_prompt)}"
        assert "node_modules" not in agentic_prompt
        assert ".opencode" not in agentic_prompt
        assert "Wrote file successfully" not in agentic_prompt
        assert "Edit applied successfully" not in agentic_prompt
        # Text-only replay opens with the strict "Return ONLY …"
        # contract, then surfaces the original request and starting
        # code in that order.
        assert agentic_prompt.startswith("## Required output format")
        assert "Return ONLY a unified diff" in agentic_prompt
        assert "## Original user request" in agentic_prompt
        assert "Fix the bug" in agentic_prompt

    def test_still_richer_than_oneshot(self):
        oneshot = extract_pairs(_noisy_trace(), "h", replay_mode="oneshot")
        agentic = extract_pairs(_noisy_trace(), "h", replay_mode="agentic")
        oneshot_prompt = oneshot[0]["prompt"]
        agentic_prompt = format_agentic_prompt(
            agentic[0]["prompt"], agentic[0]["agentic_context"],
        )
        assert len(agentic_prompt) > len(oneshot_prompt) * 1.5
        assert "FAILED" in agentic_prompt or "AssertionError" in agentic_prompt
        assert "list_tasks" in agentic_prompt


class TestTaskFooter:

    def test_task_section_repeated_at_end(self):
        ctx = {
            "file_edits": [{"path": "a.py", "content": "code"}],
        }
        out = format_agentic_prompt("My original request.", ctx)
        # Contract-first: the strict "Return ONLY …" block is what
        # the model sees before anything else.
        assert out.startswith("## Required output format")
        assert "Return ONLY" in out
        # The original user request still appears inline so the
        # model can still anchor on it — it is simply no longer the
        # first thing in the prompt.
        assert "## Original user request" in out
        request_pos = out.index("## Original user request")
        assert "My original request." in out[request_pos:]

    def test_no_task_footer_when_no_context(self):
        """With no context, format returns the raw prompt unchanged."""
        out = format_agentic_prompt("just a request", {})
        assert out == "just a request"


# ---------------------------------------------------------------------------
# Summary-style reasoning filter
# ---------------------------------------------------------------------------


class TestSummaryReasoning:

    def test_all_done_is_summary(self):
        assert _is_summary_reasoning("All done. Let me provide a summary.")

    def test_let_me_summarize_is_summary(self):
        assert _is_summary_reasoning("Let me summarize what we did.")

    def test_provide_a_summary_is_summary(self):
        assert _is_summary_reasoning(
            "The user is asking me to provide a summary of what we've done."
        )

    def test_in_this_conversation_is_summary(self):
        assert _is_summary_reasoning(
            "So far in this conversation we fixed the bug."
        )

    def test_clean_up_is_summary(self):
        assert _is_summary_reasoning("Let me clean up the test tasks I created.")

    def test_all_cli_commands_work_is_summary(self):
        assert _is_summary_reasoning(
            "All CLI commands work correctly now, moving on."
        )

    def test_diagnosis_is_not_summary(self):
        assert not _is_summary_reasoning(
            "I need to investigate why the list command prints nothing."
        )

    def test_action_is_not_summary(self):
        assert not _is_summary_reasoning(
            "I'll update main() to pass the tasks_file parameter."
        )

    def test_empty_is_summary(self):
        assert _is_summary_reasoning("")


class TestReasoningSignalScore:

    def test_diagnosis_scores_higher_than_plain(self):
        diagnosis = _reasoning_signal_score(
            "The bug is in list_tasks — it returns an empty iterator."
        )
        plain = _reasoning_signal_score("Now I'll check the file layout.")
        assert diagnosis > plain

    def test_summary_scores_below_plain(self):
        summary = _reasoning_signal_score("All done. Let me summarize.")
        plain = _reasoning_signal_score("I'll check the file layout.")
        assert summary < plain
        assert summary < 0

    def test_error_language_promoted(self):
        assert _reasoning_signal_score(
            "root cause: file handle closed before read"
        ) >= 5


class TestReasoningPostFinalAssistantFiltered:
    """Reasoning AFTER the final assistant event is treated as post-hoc and
    dropped — this is where summary narration lives in real traces.
    """

    def test_reasoning_after_final_assistant_dropped(self):
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "fix the bug"}},
            {"seq": 1, "kind": "reasoning", "payload": {
                "text": "The bug is that x is null — I need to guard against that.",
            }},
            {"seq": 2, "kind": "assistant", "payload": {"text": "done"}},
            {"seq": 3, "kind": "reasoning", "payload": {
                "text": "Let me summarize what we did for the user.",
            }},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        reasoning = ctx.get("reasoning", [])
        assert len(reasoning) == 1
        assert "bug" in reasoning[0]
        assert "summarize" not in reasoning[0].lower()

    def test_scored_reasoning_picks_diagnosis_over_plain(self):
        """When multiple candidates survive summary + post-final filtering,
        the scorer should keep the diagnosis one."""
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "fix it"}},
            {"seq": 1, "kind": "reasoning", "payload": {
                "text": "Let me check the file layout first.",
            }},
            {"seq": 2, "kind": "reasoning", "payload": {
                "text": "Found the bug — the handle was closed before read.",
            }},
            {"seq": 3, "kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None, max_reasoning=1,
        )
        assert len(ctx["reasoning"]) == 1
        assert "bug" in ctx["reasoning"][0]


# ---------------------------------------------------------------------------
# Pytest / Python warning filter
# ---------------------------------------------------------------------------


class TestPytestWarningNoise:

    def test_urllib3_warning_preamble_is_noise(self):
        text = (
            "Tool output (bash):\n"
            "/path/lib/python3.9/site-packages/urllib3/__init__.py:35: "
            "NotOpenSSLWarning: urllib3 only supports OpenSSL 1.1.1+\n"
            "  warnings.warn("
        )
        assert _is_pytest_warning_noise(text)

    def test_pytest_deprecation_is_noise(self):
        text = (
            "site-packages/_pytest/config/__init__.py:1234: "
            "PytestDeprecationWarning: something deprecated\n"
            "  warnings.warn(msg, PytestDeprecationWarning)"
        )
        assert _is_pytest_warning_noise(text)

    def test_plain_test_output_is_not_noise(self):
        text = "============ 3 passed, 1 failed in 0.2s ============"
        assert not _is_pytest_warning_noise(text)

    def test_real_error_is_not_noise(self):
        text = "E   AssertionError: expected 3, got 0"
        assert not _is_pytest_warning_noise(text)

    def test_pytest_warning_caught_by_low_signal_filter(self):
        text = (
            "Tool output (bash):\n"
            "site-packages/urllib3/__init__.py:35: NotOpenSSLWarning\n"
            "site-packages/_pytest/config/__init__.py:1234: PytestDeprecationWarning\n"
            "  warnings.warn(msg)"
        )
        assert _is_low_signal_tool_output(text)


# ---------------------------------------------------------------------------
# Tool-call payload drop
# ---------------------------------------------------------------------------


class TestToolCallFilter:

    def test_bare_tool_call_summary_is_low_signal(self):
        line = 'Tool call: bash({"command":"ls -la"})'
        assert _is_low_signal_tool_output(line)

    def test_tool_call_payload_filtered_from_context(self):
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "run tests"}},
            {"seq": 1, "kind": "tool_call", "payload": {
                "name": "bash", "input": '{"command": "pytest"}',
            }},
            {"seq": 2, "kind": "tool_result", "payload": {
                "name": "bash", "output": "FAILED test_x - AssertionError",
            }},
            {"seq": 3, "kind": "assistant", "payload": {"text": "fixed"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        outputs = ctx.get("tool_outputs", [])
        assert len(outputs) == 1
        assert "FAILED" in outputs[0]
        assert not any(o.startswith("Tool call:") for o in outputs)


# ---------------------------------------------------------------------------
# Edit-supersedes-read global rule
# ---------------------------------------------------------------------------


class TestEditSupersedesReadGlobally:

    def test_file_reads_dropped_when_any_edit_exists(self):
        """Even reads of UNRELATED paths are dropped if any edit occurred,
        because the edited file(s) carry the strongest signal."""
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "fix it"}},
            {"seq": 1, "kind": "file_read", "payload": {
                "path": "unrelated.py", "content": "code",
            }},
            {"seq": 2, "kind": "file_edit", "payload": {
                "path": "target.py", "new_content": "new code",
            }},
            {"seq": 3, "kind": "assistant", "payload": {"text": "done"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        assert "file_reads" not in ctx
        assert "file_edits" in ctx
        assert ctx["file_edits"][0]["path"] == "target.py"

    def test_file_reads_kept_when_no_edits(self):
        events = [
            {"seq": 0, "kind": "user", "payload": {"text": "explain"}},
            {"seq": 1, "kind": "file_read", "payload": {
                "path": "target.py", "content": "code",
            }},
            {"seq": 2, "kind": "assistant", "payload": {"text": "explained"}},
        ]
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        assert "file_reads" in ctx
        assert ctx["file_reads"][0]["path"] == "target.py"


class TestCompactDefaults:

    def test_default_caps_are_tight(self):
        """Defaults keep prompts compact even when many events exist.

        Generate an event stream with 5 edits, 10 tool results, 5 reasoning
        entries and check the default extraction returns only the capped
        subset (2 edits / 4 results / 1 reasoning).
        """
        events = [{"seq": 0, "kind": "user", "payload": {"text": "fix it"}}]
        for i in range(5):
            events.append({
                "seq": 10 + i, "kind": "file_edit",
                "payload": {"path": f"f{i}.py", "new_content": f"code {i}"},
            })
        for i in range(10):
            events.append({
                "seq": 30 + i, "kind": "tool_result",
                "payload": {"name": "bash", "output": f"err on line {i}"},
            })
        for i in range(5):
            events.append({
                "seq": 50 + i, "kind": "reasoning",
                "payload": {"text": f"diagnosis step {i}: bug in foo"},
            })
        events.append({
            "seq": 100, "kind": "assistant", "payload": {"text": "done"},
        })
        ctx = _extract_agentic_context_from_events(
            events, turn_start=0, prev_turn_start=None,
        )
        assert len(ctx.get("file_edits", [])) <= 2
        assert len(ctx.get("tool_outputs", [])) <= 4
        assert len(ctx.get("reasoning", [])) <= 1
