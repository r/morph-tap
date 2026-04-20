"""Regression suite for the text-only replay contract.

These tests codify what ``format_agentic_prompt(..., replay_target="text_only")``
promises to downstream Promptfoo evals:

* ``CREATE_CODE``   — no later-state reasoning / post-edit file leaks;
  prompt asks for source files as a text response.
* ``MODIFY_CODE``   — clean pre-modification code as starting state;
  prompt asks for a unified diff and never asks the model to *run* the
  CLI, even when the user's request mentions "run / show behaviour".
* ``FIX_BUG``       — buggy starting state + minimal failure signal;
  prompt asks for the smallest unified diff.
* Output format is explicit (diff / file / diagnosis+snippet) in every
  artifact case.
* The formatter actively discourages Qwen-style "I'll start by …"
  prose planning.
* ``replay_target="tool_agent"`` is NOT affected by any of the above
  (it stays as the legacy full-session render).

The tests are intentionally strict on *absence* as well as presence:
leakage in a replay prompt silently inflates an eval and is precisely
what broke the pocket-tasks numbers before this refactor.
"""

from __future__ import annotations

import yaml

from tap.promptfoo import generate_promptfoo_config, parse_provider
from tap.replay import (
    ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT,
    ARTIFACT_CREATE_CODE,
    ARTIFACT_DIAGNOSE_ONLY,
    ARTIFACT_FIX_BUG,
    ARTIFACT_MODIFY_CODE,
    REPLAY_TARGET_TEXT_ONLY,
    REPLAY_TARGET_TOOL_AGENT,
    classify_replay_artifact,
    format_agentic_prompt,
)


# ---------------------------------------------------------------------------
# 1. Classifier
# ---------------------------------------------------------------------------


class TestArtifactClassifier:
    """``classify_replay_artifact`` is the hinge for the whole text-only
    path — every per-artifact Task block downstream assumes this
    routing is right.  These cases pin the 5 buckets plus the CLI-demo
    escape hatch (which promotes FIX/MODIFY to CODE+EXPECTED_OUTPUT).
    """

    def test_create_prompt_routes_to_create_code(self):
        assert classify_replay_artifact("Create a CLI task manager.") == (
            ARTIFACT_CREATE_CODE
        )
        assert classify_replay_artifact("Build the core module.") == (
            ARTIFACT_CREATE_CODE
        )

    def test_fix_prompt_routes_to_fix_bug(self):
        assert classify_replay_artifact("Fix the bug in list.") == ARTIFACT_FIX_BUG
        assert classify_replay_artifact("Debug the failing test.") == (
            ARTIFACT_FIX_BUG
        )

    def test_introduce_bug_routes_to_modify_code(self):
        assert classify_replay_artifact(
            "Introduce a bug in the list command."
        ) == ARTIFACT_MODIFY_CODE

    def test_modify_prompt_routes_to_modify_code(self):
        assert classify_replay_artifact("Refactor the parser.") == (
            ARTIFACT_MODIFY_CODE
        )

    def test_show_behaviour_does_not_leak_into_classification(self):
        # Earlier behaviour promoted "... AND show the failing
        # behaviour" to a bespoke CODE_PLUS_EXPECTED_OUTPUT artifact;
        # that turned out to be a tool-agent concern dragged into the
        # text-only path.  Text-only replay deliberately drops any
        # CLI-demo sub-step — a correct response is a diff only — so
        # these prompts classify as plain MODIFY / FIX now.
        assert classify_replay_artifact(
            "Introduce a bug and show the failing behaviour."
        ) == ARTIFACT_MODIFY_CODE

        assert classify_replay_artifact(
            "Fix the bug and run the CLI to show it's fixed."
        ) == ARTIFACT_FIX_BUG

    def test_diagnose_only_routes_correctly(self):
        assert classify_replay_artifact(
            "Explain why the list command prints nothing."
        ) == ARTIFACT_DIAGNOSE_ONLY

    def test_diagnose_plus_fix_is_a_fix_prompt(self):
        # If the user asks to BOTH explain AND fix, the deliverable is
        # still a patch — diagnosis alone under-specifies the output.
        assert classify_replay_artifact(
            "Explain why list fails and fix the bug."
        ) == ARTIFACT_FIX_BUG

    def test_empty_prompt_falls_back_on_context(self):
        assert classify_replay_artifact("") == ARTIFACT_CREATE_CODE
        assert classify_replay_artifact(
            "", {"file_reads": [{"path": "a.py", "content": "x"}]}
        ) == ARTIFACT_MODIFY_CODE


# ---------------------------------------------------------------------------
# 2. CREATE_CODE prompt contract
# ---------------------------------------------------------------------------


class TestCreateCodePromptContract:

    def _ctx_with_later_state_leakage(self) -> dict:
        """Mimic the pocket-tasks "create" turn: the recorded context
        contains the AGENT's own later-state edits, a passing-test
        tool output from a subsequent turn, and reasoning that
        references a bug that hasn't been introduced yet.  None of
        that should reach the prompt.
        """
        return {
            "file_edits": [{
                "path": "pkg/__main__.py",
                "content": "# fully fixed post-session code",
            }],
            "tool_outputs": [
                "Tool output (bash): 3 passed",
                "Tool output (bash): Added task 1",
            ],
            "reasoning": [
                "Now that the tests pass I'll move on to the next turn."
            ],
            "prior_assistant": ["Created the manager and fixed the bug."],
        }

    def test_create_prompt_does_not_leak_later_state(self):
        ctx = self._ctx_with_later_state_leakage()
        out = format_agentic_prompt("Create a CLI task manager.", ctx)
        # Post-edit file content is the agent's solution — never
        # ship it.
        assert "fully fixed post-session code" not in out
        # Tool output is downstream-state leakage.
        assert "3 passed" not in out
        assert "Added task 1" not in out
        # Post-hoc narration is also leakage.
        assert "Now that the tests pass" not in out
        assert "Created the manager and fixed the bug" not in out

    def test_create_prompt_asks_for_code_artifact_directly(self):
        ctx = self._ctx_with_later_state_leakage()
        out = format_agentic_prompt("Create a CLI task manager.", ctx)
        # Contract-first: the strict "Return ONLY …" block is the
        # first thing the model sees.
        assert out.startswith("## Required output format")
        assert "Return ONLY the complete contents" in out
        assert "--- <relative/path/to/file> ---" in out
        # Original user request appears after the contract.
        assert "## Original user request" in out
        assert "Create a CLI task manager" in out

    def test_create_prompt_forbids_prose_planning(self):
        ctx = self._ctx_with_later_state_leakage()
        out = format_agentic_prompt("Create a CLI task manager.", ctx)
        assert "Do not say \"I'll\"" in out
        assert "Do not narrate" in out


# ---------------------------------------------------------------------------
# 3. MODIFY_CODE / INTRODUCE_BUG prompt contract
# ---------------------------------------------------------------------------


class TestModifyCodePromptContract:

    def _ctx_with_clean_pre_mod_file(self) -> dict:
        return {
            "file_reads": [{
                "path": "pkg/__main__.py",
                "content": (
                    "def list_tasks(tasks):\n"
                    "    for t in tasks:\n"
                    "        print(t)\n"
                ),
            }],
            "file_edits": [{
                "path": "pkg/__main__.py",
                "content": (
                    "def list_tasks(tasks):\n"
                    "    return  # BUG\n"
                    "    for t in tasks:\n"
                    "        print(t)\n"
                ),
            }],
            "tool_outputs": [
                "Tool call: bash(python -m pkg list)",
                "Tool output (bash): (no output — the bug swallows it)",
            ],
        }

    def test_modify_uses_pre_modification_state(self):
        ctx = self._ctx_with_clean_pre_mod_file()
        out = format_agentic_prompt("Introduce a bug in list.", ctx)
        # Pre-modification file_reads should appear.
        assert "for t in tasks:" in out
        assert "print(t)" in out
        # Post-modification file_edits (the buggy file we just wrote)
        # must NOT appear — that's the answer we're asking for.
        assert "BUG" not in out
        # And the CLI demo tool output is leakage for MODIFY turns.
        assert "python -m pkg list" not in out
        assert "no output" not in out

    def test_modify_asks_for_unified_diff_not_prose(self):
        ctx = self._ctx_with_clean_pre_mod_file()
        out = format_agentic_prompt("Introduce a bug in list.", ctx)
        assert "## Required output format" in out
        assert "unified diff" in out
        assert "`--- / +++ / @@`" in out

    def test_modify_does_not_ask_model_to_run_cli(self):
        """Core pocket-tasks bug: the recorded turn said
        "introduce a bug, add a task, run the CLI, show the failing
        behaviour".  Plain MODIFY must NOT forward that workflow to
        a text-only model.

        Under the contract-first rendering we satisfy this by stating
        exactly what NOT to emit — CLI output, transcripts, prose —
        rather than by reframing "run" prose.  That is a strictly
        stronger contract and keeps the footprint small.
        """
        ctx = self._ctx_with_clean_pre_mod_file()
        out = format_agentic_prompt("Introduce a bug in list.", ctx)
        assert "Do not include expected CLI output." in out
        assert "Do not include a CLI transcript." in out
        assert "Do not include prose." in out
        # The recorded CLI invocation must not appear as an
        # instruction forwarded to the model.
        assert "python -m pkg list" not in out


# ---------------------------------------------------------------------------
# 4. FIX_BUG prompt contract
# ---------------------------------------------------------------------------


class TestFixBugPromptContract:

    def _ctx_with_buggy_state_and_failure(self) -> dict:
        return {
            "file_reads": [{
                "path": "pkg/__main__.py",
                "content": (
                    "def list_tasks(tasks):\n"
                    "    return  # BUG: exits before printing\n"
                    "    for t in tasks:\n"
                    "        print(t)\n"
                ),
            }],
            "tool_outputs": [
                "Tool output (bash): Added task 1",  # CLI demo → leakage
                (
                    "Tool output (pytest): FAILED tests/test_list.py::"
                    "test_list - AssertionError: expected 3 tasks, got 0"
                ),
            ],
            "errors": ["AssertionError: expected 3 tasks, got 0"],
        }

    def test_fix_uses_buggy_starting_state(self):
        ctx = self._ctx_with_buggy_state_and_failure()
        out = format_agentic_prompt("Fix the bug in list.", ctx)
        assert "Starting code (buggy state)" in out
        assert "BUG: exits before printing" in out

    def test_fix_includes_minimal_failure_signal(self):
        ctx = self._ctx_with_buggy_state_and_failure()
        out = format_agentic_prompt("Fix the bug in list.", ctx)
        assert "## Failure signal" in out
        # Assertion failure / traceback passes the failure-signal
        # filter.
        assert "AssertionError" in out
        # CLI demo output ("Added task 1") is stripped — it's not a
        # failure signal.
        assert "Added task 1" not in out

    def test_fix_asks_for_minimal_patch_directly(self):
        ctx = self._ctx_with_buggy_state_and_failure()
        out = format_agentic_prompt("Fix the bug in list.", ctx)
        assert out.startswith("## Required output format")
        assert "Return ONLY a unified diff" in out
        assert "minimally fixes the bug" in out
        # A full-file rewrite is explicitly forbidden.
        assert "Do not return the complete file." in out


# ---------------------------------------------------------------------------
# 5. Output format is explicit for every artifact
# ---------------------------------------------------------------------------


class TestEveryArtifactHasExplicitOutputFormat:

    _CTX: dict = {
        "file_reads": [{"path": "a.py", "content": "x = 1"}],
        "errors": ["Boom"],
    }

    _PROMPTS: dict[str, str] = {
        ARTIFACT_CREATE_CODE: "Create a CLI.",
        ARTIFACT_MODIFY_CODE: "Refactor the parser.",
        ARTIFACT_FIX_BUG: "Fix the bug.",
        ARTIFACT_DIAGNOSE_ONLY: "Explain why this fails.",
        ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT: (
            "Introduce a bug and show the failing behaviour."
        ),
    }

    def test_every_artifact_has_required_output_format_block(self):
        for artifact, prompt in self._PROMPTS.items():
            out = format_agentic_prompt(
                prompt, self._CTX, artifact=artifact,
            )
            assert "## Required output format" in out, (
                f"{artifact} missing output-format block"
            )

    def test_every_artifact_forbids_prose_planning(self):
        for artifact, prompt in self._PROMPTS.items():
            out = format_agentic_prompt(
                prompt, self._CTX, artifact=artifact,
            )
            assert "Do not say \"I'll\"" in out, (
                f"{artifact} failed to forbid narration"
            )

    def test_diagnose_only_requires_diagnosis_plus_snippet(self):
        out = format_agentic_prompt(
            "Explain why this fails.",
            self._CTX,
            artifact=ARTIFACT_DIAGNOSE_ONLY,
        )
        assert "2-6 sentence diagnosis" in out
        assert "corrected snippet" in out

    def test_code_plus_expected_output_requires_diff_only(self):
        """The CODE_PLUS_EXPECTED_OUTPUT artifact is retained only for
        back-compat callers that pass it in explicitly.  The classifier
        never routes to it under the text-only replay target.  When it
        IS passed in the contract is strict diff-only with explicit
        anti-leakage clauses for every tool-demo artefact the original
        agent turn would otherwise drag in.
        """
        out = format_agentic_prompt(
            "Introduce a bug and show the failing behaviour.",
            self._CTX,
            artifact=ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT,
        )
        assert "Return ONLY a unified diff" in out
        assert "Do not include an `Expected output:` block." in out
        assert "Do not include CLI transcripts." in out


# ---------------------------------------------------------------------------
# 6. Text-only vs tool-agent divergence
# ---------------------------------------------------------------------------


class TestTextOnlyVsToolAgentDivergence:
    """The two replay targets are not compatible.  Text-only rejects
    several sections the tool-agent render keeps, and vice versa —
    these tests pin the divergence so future refactors can't silently
    merge the two paths.
    """

    _CTX = {
        "file_reads": [{"path": "a.py", "content": "code"}],
        "tool_outputs": ["Tool output (bash): 3 passed"],
        "prior_assistant": ["I ran the tests."],
        "reasoning": ["The root cause is X."],
        "errors": ["Boom"],
    }

    def test_text_only_drops_tool_outputs_and_reasoning(self):
        out = format_agentic_prompt(
            "Fix the bug.", self._CTX, replay_target=REPLAY_TARGET_TEXT_ONLY,
        )
        assert "Tool output from session" not in out
        assert "Recent assistant reasoning" not in out
        assert "Recent assistant context" not in out
        # Generic tool_agent footer is NOT present.
        assert "Continue from the recorded state" not in out

    def test_tool_agent_keeps_tool_outputs_and_reasoning(self):
        out = format_agentic_prompt(
            "Fix the bug.", self._CTX, replay_target=REPLAY_TARGET_TOOL_AGENT,
        )
        assert "Tool output from session" in out
        assert "Recent assistant reasoning" in out
        assert "Recent assistant context" in out
        assert "Continue from the recorded state" in out


# ---------------------------------------------------------------------------
# 7. Promptfoo YAML wiring
# ---------------------------------------------------------------------------


class TestPromptfooYamlTargetWiring:

    def _pair(self) -> dict:
        return {
            "prompt": "Fix the bug in list.",
            "response": "fixed",
            "timestamp": "2026-04-18T10:00:00Z",
            "trace_hash": "h1",
            "agentic_context": {
                "file_reads": [{"path": "a.py", "content": "code"}],
                "tool_outputs": ["Tool output (bash): 3 passed"],
            },
        }

    def test_default_target_is_text_only(self):
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [self._pair()], providers, replay_mode="agentic",
        )
        doc = yaml.safe_load(y)
        meta = doc["tests"][0]["metadata"]
        assert meta["replay_target"] == REPLAY_TARGET_TEXT_ONLY
        prompt = doc["tests"][0]["vars"]["prompt"]
        assert "Tool output from session" not in prompt
        assert "unified diff" in prompt

    def test_explicit_tool_agent_target_preserves_legacy_render(self):
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [self._pair()],
            providers,
            replay_mode="agentic",
            replay_target=REPLAY_TARGET_TOOL_AGENT,
        )
        doc = yaml.safe_load(y)
        meta = doc["tests"][0]["metadata"]
        assert meta["replay_target"] == REPLAY_TARGET_TOOL_AGENT
        prompt = doc["tests"][0]["vars"]["prompt"]
        assert "Tool output from session" in prompt
        assert "Continue from the recorded state" in prompt

    def test_oneshot_mode_has_no_replay_target_metadata(self):
        providers = [parse_provider("m=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [self._pair()], providers, replay_mode="oneshot",
        )
        doc = yaml.safe_load(y)
        meta = doc["tests"][0]["metadata"]
        assert "replay_target" not in meta
