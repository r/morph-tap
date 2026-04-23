"""Regression tests for modify_code schema anchoring + constraint generation.

These tests codify the policy that:

A. Schema anchoring is extracted from the target function's source and
   surfaces the actual loop shape + dict keys in modify_code prompts.
B. modify_code prompts include explicit allowed-changes, disallowed-
   changes, and required-transformation sections.
C. modify_code rubrics pick up schema-drift FAIL conditions that match
   the prompt's schema constraints.
D. fix_bug and create_code prompts/rubrics are NOT modified by this
   policy (scope guarantee).
E. Generated prompts reduce ambiguity on the real pocket-tasks
   ``list_tasks`` trace shape.
"""

from __future__ import annotations

import textwrap

import pytest

from tap.replay import (
    ARTIFACT_FIX_BUG,
    ARTIFACT_MODIFY_CODE,
    _format_text_only_prompt,
)
from tap.rubric_builders import (
    build_fix_bug_rubric,
    build_modify_code_rubric,
)
from tap.schema_anchor import (
    SchemaHints,
    extract_schema_hints,
    format_modify_code_constraints_section,
    schema_fail_conditions,
)


# ---------------------------------------------------------------------------
# Canonical list_tasks fixture — mirrors the real pocket-tasks source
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


def _agentic_context_with_list_tasks() -> dict[str, object]:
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
# A. Schema extraction
# ---------------------------------------------------------------------------


class TestExtractSchemaHints:
    def test_pocket_tasks_list_tasks_returns_full_schema(self):
        hints = extract_schema_hints(_LIST_TASKS_SOURCE, "list_tasks")
        assert hints.loop_variable == "t"
        assert hints.iterable_variable == "tasks"
        assert hints.subscript_keys == {"t": ["done", "id", "name"]}
        assert hints.has_any_hints is True

    def test_target_function_absent_returns_empty_hints(self):
        hints = extract_schema_hints(_LIST_TASKS_SOURCE, "nope")
        assert hints.has_any_hints is False
        assert hints.subscript_keys == {}

    def test_trace_footer_annotation_is_tolerated(self):
        """Morph's ``(End of file - total N lines)`` footer must not
        prevent schema extraction — real traces include it."""
        annotated = _LIST_TASKS_SOURCE + "\n\n(End of file - total 42 lines)\n"
        hints = extract_schema_hints(annotated, "list_tasks")
        assert hints.has_any_hints is True
        assert "done" in hints.subscript_keys["t"]

    def test_function_without_dict_access_has_no_keys(self):
        src = textwrap.dedent(
            """
            def f():
                x = 1
                return x + 2
            """
        ).strip()
        hints = extract_schema_hints(src, "f")
        assert hints.subscript_keys == {}
        assert hints.loop_variable is None
        assert hints.has_any_hints is False

    def test_malformed_source_returns_empty_hints(self):
        hints = extract_schema_hints("def broken(\n    :::", "broken")
        assert hints.has_any_hints is False

    def test_duplicate_keys_are_deduplicated_in_discovery_order(self):
        src = textwrap.dedent(
            """
            def f(items):
                for i in items:
                    print(i["name"], i["id"], i["name"], i["status"])
            """
        ).strip()
        hints = extract_schema_hints(src, "f")
        assert hints.subscript_keys == {"i": ["name", "id", "status"]}


# ---------------------------------------------------------------------------
# B. Prompt rendering — schema + allowed/disallowed/transformation
# ---------------------------------------------------------------------------


class TestModifyCodePromptAnchoring:
    """Prompts generated for modify_code include the constraints section."""

    def _render(self, *, prompt_text: str) -> str:
        return _format_text_only_prompt(
            prompt_text,
            _agentic_context_with_list_tasks(),
            artifact=ARTIFACT_MODIFY_CODE,
            output_mode="function_only",
            target_function="list_tasks",
            max_context_chars=10_000,
            max_file_content_chars=10_000,
            max_item_chars=400,
        )

    def test_schema_block_names_actual_keys(self):
        rendered = self._render(
            prompt_text="Introduce a bug in the `list` command."
        )
        assert "## Important — constraints" in rendered
        assert "Schema (do not drift):" in rendered
        assert '`"done"`' in rendered
        assert '`"id"`' in rendered
        assert '`"name"`' in rendered
        assert "for t in tasks:" in rendered

    def test_prompt_mentions_bracket_not_attribute_access(self):
        rendered = self._render(
            prompt_text="Modify list_tasks so it prints nothing."
        )
        assert 't["done"]' in rendered
        # The canonical anti-pattern — surfaced by name so the model
        # cannot claim it was "not told" to avoid attribute access.
        assert "t.done" in rendered

    def test_allowed_changes_section_present(self):
        rendered = self._render(
            prompt_text="Change list_tasks behavior."
        )
        assert "Allowed changes:" in rendered
        assert "You may ONLY modify logic inside `list_tasks`." in rendered

    def test_disallowed_changes_section_present(self):
        rendered = self._render(
            prompt_text="Change list_tasks behavior."
        )
        assert "Disallowed changes (hard failures):" in rendered
        assert "Do NOT introduce new dict fields." in rendered
        assert "Do NOT rename existing dict keys." in rendered
        assert "Do NOT change the data structure" in rendered

    def test_required_transformation_section_present(self):
        rendered = self._render(
            prompt_text="Change list_tasks behavior."
        )
        assert "Required transformation:" in rendered
        # Transformation framing replaces vague "bug" language with an
        # explicit deterministic-behavior instruction.
        assert "deterministic behavior change" in rendered

    def test_constraints_appear_before_starting_code(self):
        rendered = self._render(prompt_text="Change list_tasks.")
        constraints_idx = rendered.index("## Important — constraints")
        starting_idx = rendered.index("## Starting code")
        assert constraints_idx < starting_idx

    def test_constraints_appear_after_original_request(self):
        rendered = self._render(prompt_text="Change list_tasks.")
        request_idx = rendered.index("## Original user request")
        constraints_idx = rendered.index("## Important — constraints")
        assert request_idx < constraints_idx


# ---------------------------------------------------------------------------
# C. Scope — fix_bug + create_code prompts are NOT modified
# ---------------------------------------------------------------------------


class TestScopeFixBugUnchanged:
    """The schema-anchoring section only appears in modify_code prompts."""

    def test_fix_bug_has_no_constraints_section(self):
        rendered = _format_text_only_prompt(
            "Fix the bug in list_tasks so tasks are shown.",
            _agentic_context_with_list_tasks(),
            artifact=ARTIFACT_FIX_BUG,
            output_mode="function_only",
            target_function="list_tasks",
            max_context_chars=10_000,
            max_file_content_chars=10_000,
            max_item_chars=400,
        )
        assert "## Important — constraints" not in rendered
        assert "Schema (do not drift)" not in rendered
        assert "Disallowed changes" not in rendered

    def test_fix_bug_rubric_has_no_schema_drift_clauses(self):
        rubric, _ = build_fix_bug_rubric(
            prompt="Fix list_tasks so tasks are printed.",
            agentic_context=_agentic_context_with_list_tasks(),
            output_mode="function_only",
        )
        assert "schema drift" not in rubric
        assert "dict → attribute" not in rubric


# ---------------------------------------------------------------------------
# D. Rubric alignment — schema drift FAILs match prompt constraints
# ---------------------------------------------------------------------------


class TestModifyCodeRubricSchemaAlignment:
    def test_rubric_contains_schema_drift_reject_clauses(self):
        rubric, summary = build_modify_code_rubric(
            prompt="Modify list_tasks so it prints nothing.",
            agentic_context=_agentic_context_with_list_tasks(),
            output_mode="function_only",
        )
        assert "schema drift" in rubric
        assert "invented" in rubric or "inventing" in rubric
        assert "dict → attribute" in rubric
        assert "data structure" in rubric

    def test_rubric_whitelists_exact_keys_from_function(self):
        rubric, _ = build_modify_code_rubric(
            prompt="Modify list_tasks.",
            agentic_context=_agentic_context_with_list_tasks(),
            output_mode="function_only",
        )
        for key in ("done", "id", "name"):
            assert f'`"{key}"`' in rubric

    def test_rubric_summary_surfaces_schema_metadata(self):
        _, summary = build_modify_code_rubric(
            prompt="Modify list_tasks.",
            agentic_context=_agentic_context_with_list_tasks(),
            output_mode="function_only",
        )
        assert summary["schema_anchor_has_hints"] is True
        assert summary["schema_anchor_loop_variable"] == "t"
        assert summary["schema_anchor_iterable_variable"] == "tasks"
        assert summary["schema_anchor_subscript_keys"] == {
            "t": ["done", "id", "name"]
        }
        assert isinstance(summary["schema_fail_conditions"], list)
        assert summary["schema_fail_conditions"], (
            "modify_code rubrics must always emit at least the "
            "structural reject conditions"
        )

    def test_diff_mode_also_carries_schema_drift_clauses(self):
        rubric, _ = build_modify_code_rubric(
            prompt="Modify list_tasks.",
            agentic_context=_agentic_context_with_list_tasks(),
            output_mode="unified_diff",
        )
        assert "schema drift" in rubric

    def test_rubric_falls_back_when_no_schema_available(self):
        """Even without extractable schema hints the rubric still
        emits the structural reject conditions, so the judge can still
        fail invented keys / data-structure swaps."""
        src = "def f():\n    return 1\n"
        rubric, summary = build_modify_code_rubric(
            prompt="Modify f.",
            agentic_context={
                "file_reads": [{"path": "/repo/x.py", "content": src}],
                "file_edits": [],
                "errors": [],
                "failure_signals": [],
                "tool_outputs": [],
                "reasoning": [],
                "prior_assistant": [],
            },
            output_mode="function_only",
        )
        assert summary["schema_anchor_has_hints"] is False
        # Structural conditions (data-structure / out-of-function)
        # still fire even without per-key whitelist.
        assert "data structure" in rubric


# ---------------------------------------------------------------------------
# E. Reduced ambiguity — prompt + rubric talk about the same constraints
# ---------------------------------------------------------------------------


class TestPromptRubricConsistency:
    def test_every_schema_key_in_prompt_is_also_in_rubric(self):
        ctx = _agentic_context_with_list_tasks()
        rendered = _format_text_only_prompt(
            "Modify list_tasks.",
            ctx,
            artifact=ARTIFACT_MODIFY_CODE,
            output_mode="function_only",
            target_function="list_tasks",
            max_context_chars=10_000,
            max_file_content_chars=10_000,
            max_item_chars=400,
        )
        rubric, _ = build_modify_code_rubric(
            prompt="Modify list_tasks.",
            agentic_context=ctx,
            output_mode="function_only",
        )
        for key in ("done", "id", "name"):
            quoted = f'`"{key}"`'
            assert quoted in rendered, f"prompt missing key {key}"
            assert quoted in rubric, f"rubric missing key {key}"

    def test_structural_prohibitions_in_prompt_match_rubric(self):
        ctx = _agentic_context_with_list_tasks()
        rendered = _format_text_only_prompt(
            "Modify list_tasks.",
            ctx,
            artifact=ARTIFACT_MODIFY_CODE,
            output_mode="function_only",
            target_function="list_tasks",
            max_context_chars=10_000,
            max_file_content_chars=10_000,
            max_item_chars=400,
        )
        rubric, _ = build_modify_code_rubric(
            prompt="Modify list_tasks.",
            agentic_context=ctx,
            output_mode="function_only",
        )
        # Every high-level prohibition in the prompt has a
        # corresponding reject clause in the rubric.
        assert "Do NOT change the data structure" in rendered
        assert "data structure" in rubric
        assert "Do NOT use attribute access on dict items" in rendered
        assert "dict → attribute" in rubric
        assert "outside `list_tasks`" in rendered
        assert "outside `list_tasks`" in rubric


# ---------------------------------------------------------------------------
# Direct unit coverage of helpers
# ---------------------------------------------------------------------------


class TestFormatModifyCodeConstraintsSection:
    def test_schema_block_omitted_when_no_hints(self):
        hints = SchemaHints()
        block = format_modify_code_constraints_section(
            target_function="f", hints=hints
        )
        assert "Schema (do not drift)" not in block
        # But the other sections are still emitted — constraints do not
        # depend on schema extraction succeeding.
        assert "Allowed changes:" in block
        assert "Disallowed changes (hard failures):" in block
        assert "Required transformation:" in block

    def test_schema_block_rendered_when_hints_present(self):
        hints = SchemaHints(
            loop_variable="t",
            iterable_variable="tasks",
            subscript_keys={"t": ["done"]},
        )
        block = format_modify_code_constraints_section(
            target_function="f", hints=hints
        )
        assert "Schema (do not drift):" in block
        assert "for t in tasks:" in block
        assert '`"done"`' in block


class TestSchemaFailConditions:
    def test_always_emits_structural_conditions(self):
        conds = schema_fail_conditions(
            target_function="f", hints=SchemaHints()
        )
        assert any("data structure" in c for c in conds)
        assert any("outside `f`" in c for c in conds)

    def test_key_whitelist_when_hints_present(self):
        hints = SchemaHints(
            loop_variable="t",
            iterable_variable="tasks",
            subscript_keys={"t": ["done"]},
        )
        conds = schema_fail_conditions(target_function="f", hints=hints)
        assert any('`"done"`' in c for c in conds)
        assert any("schema drift" in c for c in conds)


# ---------------------------------------------------------------------------
# F. Transitive schema resolution — the "pocket-tasks refactor" case
# ---------------------------------------------------------------------------


_LIST_TASKS_REFACTORED_SOURCE = textwrap.dedent(
    '''
    """Pocket Tasks package."""

    import sys


    def load_tasks() -> list[dict]:
        return []


    def save_tasks(tasks):
        pass


    def _format_task(task: dict) -> str:
        status = "X" if task["done"] else " "
        return f"[{status}] {task['id']}: {task['name']}\\n"


    def add_task(name: str) -> None:
        tasks = load_tasks()
        new_id = max((t["id"] for t in tasks), default=0) + 1
        tasks.append({"id": new_id, "name": name, "done": False})
        save_tasks(tasks)


    def list_tasks() -> None:
        """List all tasks."""
        tasks = load_tasks()
        if not tasks:
            sys.stdout.write("No tasks\\n")
            return
        for t in tasks:
            sys.stdout.write(_format_task(t))


    def done_task(task_id: int) -> None:
        tasks = load_tasks()
        for t in tasks:
            if t["id"] == task_id:
                t["done"] = True
                save_tasks(tasks)
                return
    '''
).strip()


class TestTransitiveSchemaResolution:
    """Targets functions that delegate record handling to helpers.

    When the target itself has no subscripts (refactored to call a
    helper), the extractor must still surface the real schema by
    following the helper call and/or sibling iterators.  Otherwise
    the two modify_code tasks in a single project get *different*
    schema anchoring strength — the exact inconsistency this refactor
    closes.
    """

    def test_helper_call_contributes_keys_via_argument_binding(self):
        src = textwrap.dedent(
            """
            def _format_task(task):
                return f"{task['name']} {task['id']} {task['done']}"

            def list_tasks():
                tasks = load()
                for t in tasks:
                    print(_format_task(t))
            """
        ).strip()
        hints = extract_schema_hints(src, "list_tasks")
        assert hints.subscript_keys == {"t": ["name", "id", "done"]}
        assert "_format_task" in hints.source_functions
        assert "list_tasks" in hints.source_functions

    def test_helper_param_renamed_back_to_target_loop_variable(self):
        """Keys discovered in a helper are stored under the *target's*
        loop variable name, not the helper's parameter name — so the
        prompt and rubric talk about ``t`` even when the helper used
        ``task``."""
        src = textwrap.dedent(
            """
            def render(row):
                return row["name"]

            def show():
                for x in rows:
                    print(render(x))
            """
        ).strip()
        hints = extract_schema_hints(src, "show")
        assert hints.subscript_keys == {"x": ["name"]}
        # Helper's param was ``row`` — must not leak into subscript_keys.
        assert "row" not in hints.subscript_keys

    def test_sibling_iterator_contributes_keys(self):
        """When no helper is called, a sibling function iterating the
        same collection still anchors the schema."""
        src = textwrap.dedent(
            """
            def list_tasks():
                for t in tasks:
                    pass

            def done_task(n):
                for t in tasks:
                    if t["id"] == n:
                        t["done"] = True
            """
        ).strip()
        hints = extract_schema_hints(src, "list_tasks")
        assert hints.subscript_keys.get("t") == ["id", "done"]
        assert "done_task" in hints.source_functions

    def test_sibling_iterator_requires_matching_iterable_name(self):
        """Keys from loops over a *different* collection must NOT be
        merged — two CRUD functions iterating over ``tasks`` describe
        the same record; a loop over ``users`` does not."""
        src = textwrap.dedent(
            """
            def list_tasks():
                for t in tasks:
                    pass

            def list_users():
                for u in users:
                    print(u["email"], u["name"])
            """
        ).strip()
        hints = extract_schema_hints(src, "list_tasks")
        assert hints.subscript_keys == {}
        # source_functions only contains the target because no keys
        # were transitively discovered.
        assert hints.source_functions == ["list_tasks"]

    def test_pocket_tasks_refactored_list_tasks_recovers_full_schema(self):
        """The canonical regression: ``list_tasks`` refactored to call
        ``_format_task(t)`` must still report ``done``, ``id``, ``name``."""
        hints = extract_schema_hints(
            _LIST_TASKS_REFACTORED_SOURCE, "list_tasks"
        )
        assert hints.loop_variable == "t"
        assert hints.iterable_variable == "tasks"
        assert hints.subscript_keys["t"] == ["done", "id", "name"]
        assert hints.has_strong_schema is True
        # Both the helper and the sibling iterator contributed — the
        # metadata must be honest about that.
        assert "_format_task" in hints.source_functions
        assert "done_task" in hints.source_functions

    def test_dot_get_access_counts_as_subscript(self):
        """``t.get("done", False)`` is an idiomatic dict access; it
        should be treated as a subscript key, not ignored."""
        src = textwrap.dedent(
            """
            def f(items):
                for i in items:
                    if i.get("done", False):
                        print(i["id"])
            """
        ).strip()
        hints = extract_schema_hints(src, "f")
        assert "done" in hints.subscript_keys["i"]
        assert "id" in hints.subscript_keys["i"]

    def test_attribute_call_chains_not_treated_as_dict_access(self):
        """``sys.stdout.write(...)`` must not be interpreted as a
        subscript on ``sys``."""
        src = textwrap.dedent(
            """
            import sys
            def f():
                sys.stdout.write("hi")
            """
        ).strip()
        hints = extract_schema_hints(src, "f")
        assert hints.subscript_keys == {}

    def test_same_source_functions_metadata_is_deduped(self):
        src = textwrap.dedent(
            """
            def h(x):
                return x["a"] + x["b"]

            def t():
                for y in ys:
                    h(y)
                for z in ys:
                    h(z)
            """
        ).strip()
        hints = extract_schema_hints(src, "t")
        # ``h`` appears twice as a callee but source_functions is
        # deduped; order of discovery is preserved.
        assert hints.source_functions.count("h") == 1


class TestConsistencyAcrossRefactoredAndInlinedTargets:
    """Two modify_code tasks on the same record type should produce
    schema blocks of the same strength regardless of whether the
    target function subscripts directly or delegates to a helper.

    This is the exact inconsistency the user reported: ``list_tasks``
    inlined produced ``{"done", "id", "name"}``; the refactored
    version produced ``{}``.  Both must agree.
    """

    def _inlined(self) -> str:
        return textwrap.dedent(
            """
            def list_tasks():
                tasks = load()
                for t in tasks:
                    status = "X" if t["done"] else " "
                    print(f"[{status}] {t['id']}: {t['name']}")

            def done_task(n):
                for t in tasks:
                    if t["id"] == n:
                        t["done"] = True
            """
        ).strip()

    def _refactored(self) -> str:
        return textwrap.dedent(
            """
            def _format(t):
                return f"{t['id']} {t['name']} {t['done']}"

            def list_tasks():
                tasks = load()
                for t in tasks:
                    print(_format(t))

            def done_task(n):
                for t in tasks:
                    if t["id"] == n:
                        t["done"] = True
            """
        ).strip()

    def test_both_produce_same_key_set(self):
        inlined = extract_schema_hints(self._inlined(), "list_tasks")
        refactored = extract_schema_hints(self._refactored(), "list_tasks")
        assert set(inlined.subscript_keys["t"]) == set(
            refactored.subscript_keys["t"]
        )
        assert {"done", "id", "name"} == set(inlined.subscript_keys["t"])

    def test_both_report_strong_schema(self):
        assert extract_schema_hints(
            self._inlined(), "list_tasks"
        ).has_strong_schema
        assert extract_schema_hints(
            self._refactored(), "list_tasks"
        ).has_strong_schema

    def test_both_yield_matching_key_whitelist_in_rubric(self):
        for src in (self._inlined(), self._refactored()):
            rubric, _ = build_modify_code_rubric(
                prompt="Modify list_tasks.",
                agentic_context={
                    "file_reads": [
                        {"path": "/repo/pocket_tasks/__init__.py", "content": src}
                    ],
                    "file_edits": [],
                    "errors": [],
                    "failure_signals": [],
                    "tool_outputs": [],
                    "reasoning": [],
                    "prior_assistant": [],
                },
                output_mode="function_only",
            )
            for key in ("done", "id", "name"):
                assert f'`"{key}"`' in rubric, (
                    f"rubric for this variant must whitelist key "
                    f"{key!r} — source: {src[:80]}"
                )

    def test_both_inject_matching_prompt_schema_block(self):
        for label, src in (
            ("inlined", self._inlined()),
            ("refactored", self._refactored()),
        ):
            rendered = _format_text_only_prompt(
                "Modify list_tasks.",
                {
                    "file_reads": [
                        {"path": "/repo/pocket_tasks/__init__.py", "content": src}
                    ],
                    "file_edits": [],
                    "errors": [],
                    "failure_signals": [],
                    "tool_outputs": [],
                    "reasoning": [],
                    "prior_assistant": [],
                },
                artifact=ARTIFACT_MODIFY_CODE,
                output_mode="function_only",
                target_function="list_tasks",
                max_context_chars=10_000,
                max_file_content_chars=10_000,
                max_item_chars=400,
            )
            for key in ("done", "id", "name"):
                assert f'`"{key}"`' in rendered, (
                    f"{label} prompt missing key {key}"
                )


# ---------------------------------------------------------------------------
# G. Rubric schema-drift coverage (t.completed, t.get(...), renames)
# ---------------------------------------------------------------------------


class TestRubricRejectsSchemaDrift:
    def _rubric_for_refactored(self) -> str:
        rubric, _ = build_modify_code_rubric(
            prompt="Modify list_tasks.",
            agentic_context={
                "file_reads": [
                    {
                        "path": "/repo/pocket_tasks/__init__.py",
                        "content": _LIST_TASKS_REFACTORED_SOURCE,
                    }
                ],
                "file_edits": [],
                "errors": [],
                "failure_signals": [],
                "tool_outputs": [],
                "reasoning": [],
                "prior_assistant": [],
            },
            output_mode="function_only",
        )
        return rubric

    def test_rubric_names_t_dot_completed_as_drift(self):
        rubric = self._rubric_for_refactored()
        # The drift warning now anchors on a key the extractor
        # actually observed in the target function rather than a
        # hardcoded example.  For the refactored fixture that means
        # one of the real record keys (done / id / name) appears as
        # the `<var>.<attr>` drift example.
        assert "schema drift: dict → attribute" in rubric
        keys = ("done", "id", "name")
        assert any(f"`t.{k}`" in rubric for k in keys), rubric

    def test_rubric_whitelists_only_real_keys(self):
        rubric = self._rubric_for_refactored()
        for key in ("done", "id", "name"):
            assert f'`"{key}"`' in rubric

    def test_rubric_rejects_data_structure_change(self):
        rubric = self._rubric_for_refactored()
        assert "data structure" in rubric
        assert "dataclass" in rubric or "tuple" in rubric

    def test_rubric_rejects_out_of_function_edits(self):
        rubric = self._rubric_for_refactored()
        assert "outside `list_tasks`" in rubric


# ---------------------------------------------------------------------------
# H. No-false-positive — non-dict functions get no schema block
# ---------------------------------------------------------------------------


class TestNoFalsePositiveSchema:
    def test_scalar_only_function_gets_no_schema_block(self):
        src = textwrap.dedent(
            """
            def add(a, b):
                return a + b
            """
        ).strip()
        rendered = _format_text_only_prompt(
            "Modify add to subtract.",
            {
                "file_reads": [{"path": "/repo/math.py", "content": src}],
                "file_edits": [],
                "errors": [],
                "failure_signals": [],
                "tool_outputs": [],
                "reasoning": [],
                "prior_assistant": [],
            },
            artifact=ARTIFACT_MODIFY_CODE,
            output_mode="function_only",
            target_function="add",
            max_context_chars=5_000,
            max_file_content_chars=5_000,
            max_item_chars=400,
        )
        # Constraints section still renders (allowed/disallowed always
        # apply); only the schema sub-block is suppressed.
        assert "## Important — constraints" in rendered
        assert "Schema (do not drift):" not in rendered

    def test_unrelated_collections_do_not_leak_keys(self):
        """A sibling function iterating a *different* collection must
        NOT contribute keys to the target's schema."""
        src = textwrap.dedent(
            """
            def list_tasks():
                for t in tasks:
                    pass

            def list_users():
                for u in users:
                    print(u["email"], u["role"])
            """
        ).strip()
        hints = extract_schema_hints(src, "list_tasks")
        # Must NOT contain ``email`` or ``role`` — those came from a
        # different collection entirely.
        all_keys = {k for keys in hints.subscript_keys.values() for k in keys}
        assert "email" not in all_keys
        assert "role" not in all_keys
