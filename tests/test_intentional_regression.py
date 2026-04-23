"""Regression tests for intentional-regression modify_code rewriting.

These tests codify the policy that when a ``modify_code`` trace's
original user request is phrased as an intentional-regression task
("introduce a bug", "make it fail", "change behavior so it breaks"):

A. Detection fires with the right category + trigger reason.
B. The replay prompt inserts a ``## Required transformation`` section
   BEFORE the ``## Original user request`` block — reframing the task
   as a deterministic end-state rewrite rather than open-ended sabotage.
C. The original request is preserved verbatim for provenance.
D. Schema anchoring (``## Important — constraints``) still fires on
   top of the regression reframing — the two features compose.
E. The rubric shifts from "intended change" framing to explicit
   end-state assertions ("zero per-item output in the non-empty
   branch", "empty-case branch preserved exactly") and picks up
   end-state FAIL conditions.
F. ``fix_bug`` tasks are NOT affected.
G. Non-regression ``modify_code`` tasks are NOT affected.
H. Regression metadata is surfaced in the rubric summary.
"""

from __future__ import annotations

import textwrap

import yaml

from tap.intentional_regression import (
    RegressionIntent,
    detect_intentional_regression,
    format_required_transformation_block,
    regression_end_state_summary,
    regression_reject_conditions,
)
from tap.promptfoo import (
    build_judge_provider,
    generate_promptfoo_config,
    parse_provider,
)
from tap.replay import (
    ARTIFACT_FIX_BUG,
    ARTIFACT_MODIFY_CODE,
    _format_text_only_prompt,
)
from tap.rubric_builders import (
    build_fix_bug_rubric,
    build_modify_code_rubric,
)


# ---------------------------------------------------------------------------
# Shared fixture — pocket-tasks style list_tasks
# ---------------------------------------------------------------------------


_LIST_TASKS_SOURCE = textwrap.dedent(
    '''
    """Pocket Tasks package."""

    import sys


    def load_tasks() -> list[dict]:
        return []


    def list_tasks() -> None:
        """List all tasks."""
        tasks = load_tasks()
        if not tasks:
            sys.stdout.write("No tasks\\n")
            return
        for t in tasks:
            status = "X" if t["done"] else " "
            sys.stdout.write(f"[{status}] {t['id']}: {t['name']}\\n")
    '''
).strip()


def _agentic_context_list_tasks() -> dict[str, object]:
    return {
        "file_reads": [
            {
                "path": "/repo/pocket_tasks/__init__.py",
                "content": _LIST_TASKS_SOURCE,
            }
        ],
        "file_edits": [],
        "errors": [],
        "failure_signals": [],
        "tool_outputs": [],
        "reasoning": [],
        "prior_assistant": [],
    }


# ---------------------------------------------------------------------------
# A. Detection
# ---------------------------------------------------------------------------


class TestDetection:
    def test_introduce_bug_prints_nothing_is_prints_nothing_category(self):
        intent = detect_intentional_regression(
            "Introduce a bug in the `list` command so that it "
            "prints nothing even when tasks exist."
        )
        assert intent is not None
        assert intent.category == "prints_nothing"
        assert intent.trigger_reason == "introduce_bug"
        assert intent.matched_phrase.lower() == "prints nothing"
        assert intent.preserved_subject == "tasks"
        assert intent.is_specific is True

    def test_plain_introduce_bug_without_end_state_is_generic(self):
        intent = detect_intentional_regression(
            "Introduce a bug in list_tasks so that it skips the first "
            "entry in the iteration."
        )
        assert intent is not None
        assert intent.category == "generic_regression"
        assert intent.trigger_reason == "introduce_bug"
        assert intent.is_specific is False

    def test_make_it_fail_is_always_fails(self):
        intent = detect_intentional_regression(
            "Make it so that the save_tasks function always fails."
        )
        assert intent is not None
        assert intent.category == "always_fails"

    def test_returns_wrong_is_returns_wrong(self):
        intent = detect_intentional_regression(
            "Change the behavior so that it returns the wrong count "
            "for completed tasks."
        )
        assert intent is not None
        assert intent.category == "returns_wrong"

    def test_break_command_without_end_state_is_generic(self):
        intent = detect_intentional_regression(
            "Break the list command."
        )
        assert intent is not None
        assert intent.category == "generic_regression"
        assert intent.trigger_reason == "break_component"

    def test_non_regression_refactor_is_not_detected(self):
        assert (
            detect_intentional_regression(
                "Refactor list_tasks for clarity and add type hints."
            )
            is None
        )

    def test_non_regression_only_prints_completed_is_not_detected(self):
        # "Only prints completed tasks" is a FILTER task, not a
        # regression — it has a deterministic positive end-state
        # already.  The existing modify_code pipeline handles it.
        assert (
            detect_intentional_regression(
                "Modify list_tasks so it only prints completed tasks."
            )
            is None
        )

    def test_empty_prompt_returns_none(self):
        assert detect_intentional_regression("") is None
        assert detect_intentional_regression("   \n  ") is None

    def test_inferred_regression_without_explicit_trigger(self):
        # "so that it always fails" is enough even without the word
        # "bug" — the end-state pattern alone signals regression.
        intent = detect_intentional_regression(
            "Modify save_tasks so that it always fails."
        )
        assert intent is not None
        assert intent.category == "always_fails"
        assert intent.trigger_reason in {
            "so_that_it_fails",
            "inferred_regression",
        }


# ---------------------------------------------------------------------------
# B. Required-transformation block rendering
# ---------------------------------------------------------------------------


class TestRequiredTransformationRendering:
    def test_prints_nothing_block_names_empty_and_non_empty_branches(self):
        intent = detect_intentional_regression(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        block = format_required_transformation_block(
            target_function="list_tasks", intent=intent
        )
        assert block.startswith("## Required transformation")
        assert "Modify `list_tasks`" in block
        assert "Required end-state:" in block
        assert "non-empty" in block
        assert "empty" in block
        assert "Preserved behavior:" in block
        assert "Acceptable local transformations:" in block
        assert "Disallowed outcomes:" in block

    def test_prints_nothing_acceptable_transformations_cover_return_and_neutralize(
        self,
    ):
        intent = detect_intentional_regression(
            "Introduce a bug so that it prints nothing even when tasks exist."
        )
        block = format_required_transformation_block(
            target_function="list_tasks", intent=intent
        )
        assert "Return early" in block
        assert "Neutralize the loop body" in block

    def test_generic_regression_defers_to_original_request(self):
        intent = detect_intentional_regression(
            "Introduce a bug in list_tasks so it skips some records."
        )
        block = format_required_transformation_block(
            target_function="list_tasks", intent=intent
        )
        assert "Required end-state:" in block
        assert "Original user request" in block or "original request" in block


# ---------------------------------------------------------------------------
# C. Replay prompt wiring
# ---------------------------------------------------------------------------


class TestReplayPromptWiring:
    def _render(self, prompt_text: str, artifact: str = ARTIFACT_MODIFY_CODE):
        return _format_text_only_prompt(
            prompt_text,
            _agentic_context_list_tasks(),
            artifact=artifact,
            output_mode="function_only",
            target_function="list_tasks",
            max_context_chars=10_000,
            max_file_content_chars=10_000,
            max_item_chars=400,
        )

    def test_modify_code_regression_inserts_required_transformation(self):
        rendered = self._render(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        assert "## Required transformation" in rendered
        assert "Required end-state:" in rendered
        assert "non-empty" in rendered

    def test_required_transformation_is_before_original_user_request(self):
        rendered = self._render(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        required_idx = rendered.index("## Required transformation")
        original_idx = rendered.index("## Original user request")
        assert required_idx < original_idx

    def test_original_user_request_is_preserved_verbatim(self):
        original = (
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        rendered = self._render(original)
        assert original in rendered

    def test_schema_anchoring_still_fires_alongside_regression(self):
        rendered = self._render(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        # Regression block + schema block coexist.
        assert "## Required transformation" in rendered
        assert "## Important — constraints" in rendered
        assert "Schema (do not drift):" in rendered
        assert '`"done"`' in rendered

    def test_non_regression_modify_task_gets_no_regression_block(self):
        rendered = self._render(
            "Modify list_tasks so it only prints completed tasks."
        )
        assert "## Required transformation" not in rendered
        # But schema anchoring still present for modify_code.
        assert "## Important — constraints" in rendered

    def test_fix_bug_task_never_gets_regression_block(self):
        rendered = self._render(
            "Introduce a bug in the `list` command so it prints nothing.",
            artifact=ARTIFACT_FIX_BUG,
        )
        # fix_bug is out of scope for this policy — no regression
        # block, no modify-code constraints block.
        assert "## Required transformation" not in rendered
        assert "## Important — constraints" not in rendered

    def test_generic_regression_still_inserts_block(self):
        rendered = self._render(
            "Introduce a bug in list_tasks so it skips some records."
        )
        assert "## Required transformation" in rendered
        # Preserved behavior bullet still named even without a
        # preserved-subject hint.
        assert "Preserved behavior:" in rendered


# ---------------------------------------------------------------------------
# D. Rubric alignment
# ---------------------------------------------------------------------------


class TestRubricAlignment:
    def _build(self, prompt_text: str) -> tuple[str, dict[str, object]]:
        return build_modify_code_rubric(
            prompt=prompt_text,
            agentic_context=_agentic_context_list_tasks(),
            output_mode="function_only",
        )

    def test_prints_nothing_rubric_grades_zero_output_end_state(self):
        rubric, _ = self._build(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        low = rubric.lower()
        assert "zero per-item output" in low
        assert "empty-case branch" in low

    def test_prints_nothing_rubric_does_not_rely_on_word_bug(self):
        rubric, _ = self._build(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        # The rubric must not carry "introduce a bug" as its
        # operative grading criterion — it evaluates the end-state.
        low = rubric.lower()
        assert "introduce a bug" not in low

    def test_prints_nothing_rubric_names_reject_clauses(self):
        rubric, _ = self._build(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        # End-state reject clauses from
        # regression_reject_conditions() must land in the rubric.
        assert "still emits per-item" in rubric
        assert "empty-case branch has been modified" in rubric

    def test_schema_drift_rejects_still_present_on_regression_rubric(self):
        rubric, _ = self._build(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        # Regression FAILs come first, but schema-drift FAILs still
        # fire — the two compose.
        assert "dict keys" in rubric.lower() or "schema" in rubric.lower()

    def test_regression_metadata_surfaces_in_summary(self):
        _, meta = self._build(
            "Introduce a bug in the `list` command so that it prints "
            "nothing even when tasks exist."
        )
        assert meta["regression_intent_detected"] is True
        assert meta["regression_intent_category"] == "prints_nothing"
        assert meta["regression_intent_trigger_reason"] == "introduce_bug"
        assert meta["regression_intent_preserved_subject"] == "tasks"

    def test_non_regression_modify_metadata_records_no_intent(self):
        _, meta = self._build(
            "Modify list_tasks so it only prints completed tasks."
        )
        assert meta["regression_intent_detected"] is False
        assert meta["regression_intent_category"] is None

    def test_fix_bug_rubric_untouched_by_regression_policy(self):
        # fix_bug still uses its own restored-behavior logic; even if
        # we hand it an "introduce a bug" prompt, the regression
        # reframing is scoped to modify_code only.
        rubric, _ = build_fix_bug_rubric(
            prompt=(
                "Introduce a bug in the `list` command so that it "
                "prints nothing even when tasks exist."
            ),
            agentic_context=_agentic_context_list_tasks(),
            output_mode="function_only",
        )
        # The fix_bug path produces a rubric string too, but the
        # regression end-state phrasing MUST NOT appear — fix_bug is
        # out of scope.
        assert "zero per-item output" not in rubric.lower()


# ---------------------------------------------------------------------------
# E. End-to-end through generate_promptfoo_config
# ---------------------------------------------------------------------------


class TestEndToEndPromptfooYaml:
    """The full YAML pipeline must propagate regression metadata and
    inject the ``## Required transformation`` block into the rendered
    prompt."""

    def _yaml(self) -> dict:
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [
                {
                    "prompt": (
                        "Introduce a bug in the `list` command so that "
                        "it prints nothing even when tasks exist."
                    ),
                    "response": "introduced",
                    "timestamp": "2026-04-18T18:06:03Z",
                    "trace_hash": "regression_hash",
                    "agentic_context": _agentic_context_list_tasks(),
                }
            ],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
        )
        return yaml.safe_load(y)

    def test_prompt_includes_required_transformation_block(self):
        doc = self._yaml()
        prompt = doc["tests"][0]["vars"]["prompt"]
        assert "## Required transformation" in prompt
        assert "## Original user request" in prompt
        # Provenance: the original trace wording survives verbatim.
        assert "Introduce a bug" in prompt

    def test_metadata_includes_regression_intent_fields(self):
        doc = self._yaml()
        meta = doc["tests"][0]["metadata"]
        assert meta["regression_intent_detected"] is True
        assert meta["regression_intent_category"] == "prints_nothing"
        assert meta["regression_intent_preserved_subject"] == "tasks"
        # Schema anchoring metadata still flows through on the same
        # case, validating composition.
        assert meta["schema_anchor_has_strong_schema"] is True
        assert "done" in meta["schema_anchor_subscript_keys"]["t"]


# ---------------------------------------------------------------------------
# F. End-state summary / reject-condition helpers
# ---------------------------------------------------------------------------


class TestEndStateHelpers:
    def test_prints_nothing_summary_mentions_zero_output_and_empty_branch(self):
        intent = RegressionIntent(
            category="prints_nothing",
            trigger_reason="introduce_bug",
            matched_phrase="prints nothing",
        )
        summary = regression_end_state_summary(intent)
        assert "zero per-item output" in summary
        assert "empty-case branch" in summary

    def test_always_fails_summary_mentions_every_invocation(self):
        intent = RegressionIntent(
            category="always_fails",
            trigger_reason="inferred_regression",
            matched_phrase="always fails",
        )
        summary = regression_end_state_summary(intent)
        assert "every invocation" in summary.lower()

    def test_reject_conditions_differ_by_category(self):
        prints = regression_reject_conditions(
            RegressionIntent(
                category="prints_nothing",
                trigger_reason="introduce_bug",
                matched_phrase="prints nothing",
            )
        )
        fails = regression_reject_conditions(
            RegressionIntent(
                category="always_fails",
                trigger_reason="inferred_regression",
                matched_phrase="always fails",
            )
        )
        assert prints != fails
        assert any("per-item" in c for c in prints)
        assert any("silently succeed" in c for c in fails)

    def test_generic_regression_reject_conditions_are_non_empty(self):
        generic = regression_reject_conditions(
            RegressionIntent(
                category="generic_regression",
                trigger_reason="introduce_bug",
                matched_phrase="Introduce a bug",
            )
        )
        assert generic  # at least one reject clause
