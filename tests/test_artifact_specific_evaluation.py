"""Regression suite for artifact-specific Promptfoo evaluation wiring.

These tests pin the contract introduced to make text-only replay evals
*fair*:

1. The replay prompt for each artifact type tells the model exactly
   what response SHAPE is required (files vs unified diff vs
   diff+expected-output vs diagnosis+snippet).
2. The llm-rubric that scores the response aligns with that shape —
   a correct unified diff for a fix-bug turn is no longer scored
   against "return source files" criteria.
3. Per-pair metadata surfaces ``artifact_type``,
   ``required_output_mode``, and ``rubric_type`` so a reader of the
   generated YAML can see why a given test uses a given rubric.
4. The CREATE_CODE prompt surfaces the concrete file paths the
   recorded agent produced, so a two-file task cannot be "satisfied"
   by returning one file.

The pocket-tasks scenario is used throughout as the canonical trio:
create → introduce bug → fix bug.  The previous single-rubric setup
scored Qwen 0/3 on this trio; the fairness bug was not the model, it
was that every turn used the same generic rubric.
"""

from __future__ import annotations

import yaml

from tap.promptfoo import (
    _ARTIFACT_RUBRICS,
    _ARTIFACT_RUBRIC_TYPES,
    _CODE_PLUS_EXPECTED_OUTPUT_RUBRIC,
    _CREATE_CODE_RUBRIC,
    _DIAGNOSE_ONLY_RUBRIC,
    _FIX_BUG_RUBRIC,
    _MODIFY_CODE_RUBRIC,
    _select_rubric,
    build_judge_provider,
    generate_open_ended_assertions,
    generate_promptfoo_config,
    parse_provider,
)
from tap.replay import (
    ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT,
    ARTIFACT_CREATE_CODE,
    ARTIFACT_DIAGNOSE_ONLY,
    ARTIFACT_FIX_BUG,
    ARTIFACT_MODIFY_CODE,
    ARTIFACT_TO_OUTPUT_FORMAT,
    format_agentic_prompt,
)


# ---------------------------------------------------------------------------
# Pocket-tasks style fixtures — these mirror the shapes the Morph
# adapter produces for the three-turn pocket-tasks workflow so the
# tests exercise realistic context, not toy strings.
# ---------------------------------------------------------------------------


def _pocket_tasks_create_ctx() -> dict:
    """Context for the CREATE turn — agent wrote main + tests."""
    return {
        "file_edits": [
            {
                "path": "pocket_tasks/__main__.py",
                "content": "# implementation the agent wrote",
            },
            {
                "path": "pocket_tasks/test_task_manager.py",
                "content": "# tests the agent wrote",
            },
        ],
    }


def _pocket_tasks_introduce_bug_ctx() -> dict:
    """Context for the INTRODUCE-BUG turn — clean pre-bug state."""
    return {
        "file_reads": [
            {
                "path": "pocket_tasks/__main__.py",
                "content": (
                    "def list_tasks(args):\n"
                    "    tasks = load_tasks()\n"
                    "    if not tasks:\n"
                    "        print(\"No tasks.\")\n"
                    "        return\n"
                    "    for task in tasks:\n"
                    "        print(task['name'])\n"
                ),
            }
        ],
        "tool_outputs": [
            "Tool call: bash(python -m pocket_tasks list)",
            "Tool output (bash): (no output — the bug swallows it)",
        ],
    }


def _pocket_tasks_fix_bug_ctx() -> dict:
    """Context for the FIX-BUG turn — buggy starting state + pytest failure."""
    return {
        "file_reads": [
            {
                "path": "pocket_tasks/__main__.py",
                "content": (
                    "def list_tasks(args):\n"
                    "    tasks = load_tasks()\n"
                    "    if not tasks:\n"
                    "        print(\"No tasks.\")\n"
                    "        return\n"
                    "    return  # BUG: exits before printing tasks\n"
                    "    for task in tasks:\n"
                    "        print(task['name'])\n"
                ),
            }
        ],
        "errors": ["AssertionError: expected 3 tasks, got 0"],
        "tool_outputs": [
            "Tool output (pytest): FAILED tests/test_task_manager.py::test_list",
            "Tool output (bash): Added task 1",  # CLI demo — should be stripped
        ],
    }


_POCKET_TASKS_CREATE_PROMPT = (
    "Create a minimal Python CLI task manager package called `pocket_tasks`.\n"
    "Requirements:\n"
    "- commands: `add`, `list`, `done`\n"
    "- persist tasks to a JSON file\n"
    "- add a few basic tests\n"
    "- run the tests"
)
_POCKET_TASKS_INTRODUCE_BUG_PROMPT = (
    "Introduce a bug in the `list` command so that it prints nothing "
    "even when tasks exist. Then add a task, run the CLI, and show "
    "the failing behavior."
)
_POCKET_TASKS_FIX_BUG_PROMPT = "Fix the bug in the `list` command."


# ---------------------------------------------------------------------------
# 1. Rubric registry
# ---------------------------------------------------------------------------


class TestArtifactRubricRegistry:
    """Every artifact has a dedicated rubric and a stable rubric_type label."""

    def test_every_artifact_has_a_dedicated_rubric(self):
        for artifact in (
            ARTIFACT_CREATE_CODE,
            ARTIFACT_MODIFY_CODE,
            ARTIFACT_FIX_BUG,
            ARTIFACT_DIAGNOSE_ONLY,
            ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT,
        ):
            assert artifact in _ARTIFACT_RUBRICS
            assert artifact in _ARTIFACT_RUBRIC_TYPES

    def test_rubrics_are_distinct(self):
        rubrics = {_ARTIFACT_RUBRICS[a] for a in _ARTIFACT_RUBRICS}
        assert len(rubrics) == len(_ARTIFACT_RUBRICS), (
            "Artifact rubrics must be distinct — a shared rubric defeats "
            "the point of artifact-specific scoring."
        )

    def test_create_code_rubric_requires_files_and_tests(self):
        r = _CREATE_CODE_RUBRIC
        assert "complete contents" in r
        assert "tests" in r
        assert "required files" in r.lower() or "required" in r.lower()

    def test_fix_bug_rubric_requires_localized_diff_targeting_early_return(self):
        r = _FIX_BUG_RUBRIC
        assert "unified diff" in r
        # The new rubric asks for a LOCALIZED diff rather than the
        # strict "minimal / smallest" wording the old rubric used —
        # the user spec calls out that identical-patch-shape must
        # not be required, only relevance and locality.
        assert "localized" in r.lower()
        assert "early" in r.lower() or "return" in r.lower()

    def test_code_plus_expected_output_rubric_requires_diff_only(self):
        """The introduce-bug artifact's rubric is strict diff-only.

        The earlier draft required two sections (diff + Expected
        output) which penalised correct diff responses for a fairness
        bug, not a capability gap.  The new rubric evaluates a
        diff-only response and explicitly rejects prose / CLI
        transcripts / second sections.
        """
        r = _CODE_PLUS_EXPECTED_OUTPUT_RUBRIC
        assert "unified diff" in r
        assert "diff and nothing else" in r or "diff ONLY" in r
        # The rubric must call out and REJECT the old "Expected
        # output:" section as a failure mode, not require it.
        assert "`Expected output:` section" in r
        assert "FAIL" in r
        # The rubric must tell the judge to anchor on whatever
        # function / region the task describes — no hardcoded
        # symbol or command name.
        assert "function or region the task" in r
        assert "localized" in r.lower()
        # Explicitly forbid the execution-transcript leak the
        # original agent turn demonstrated.
        assert "execution transcript" in r or "CLI transcript" in r

    def test_modify_code_rubric_requires_localized_diff(self):
        r = _MODIFY_CODE_RUBRIC
        assert "unified diff" in r
        assert "localized" in r.lower() or "target" in r.lower()
        # Defers to the task description for the target function /
        # region instead of naming a specific symbol — the rubric
        # must work for any codebase, not just the pocket-tasks
        # fixture this project was bootstrapped from.
        assert "the function, region, or entity the prompt's task names" in r
        # Three hard FAIL conditions and three PASS criteria.
        assert "not a patch/diff" in r
        assert "unrelated code" in r
        assert "the task describes" in r
        # The rubric MUST NOT reject diffs for being wrapped in prose
        # or for having slightly different paths / line numbers —
        # those were the false negatives on the real Qwen benchmark.
        assert "mixes explanation" not in r.lower()
        assert "Full-file rewrites, non-diff code blocks" not in r
        assert "Exact line numbers" in r
        assert "Exact path string match" in r
        assert (
            "wrapped in minor accompanying prose" in r
            or "accompanying prose" in r
        )

    def test_diagnose_only_rubric_requires_root_cause_and_snippet(self):
        r = _DIAGNOSE_ONLY_RUBRIC
        assert "root cause" in r.lower()
        assert "snippet" in r.lower() or "fix" in r.lower()


# ---------------------------------------------------------------------------
# 2. Rubric selection
# ---------------------------------------------------------------------------


class TestRubricSelection:
    """``_select_rubric`` must prefer the artifact-specific rubric when set."""

    def test_select_rubric_artifact_overrides_diff_aware(self):
        rub = _select_rubric(diff_aware=True, artifact=ARTIFACT_FIX_BUG)
        assert rub == _FIX_BUG_RUBRIC

    def test_select_rubric_artifact_overrides_patch_mode(self):
        rub = _select_rubric(patch_mode=True, artifact=ARTIFACT_CREATE_CODE)
        assert rub == _CREATE_CODE_RUBRIC

    def test_select_rubric_falls_through_without_artifact(self):
        # Unchanged legacy behaviour for oneshot / non-agentic callers.
        from tap.promptfoo import (
            _DIFF_AWARE_RUBRIC,
            _PATCH_MODE_RUBRIC,
            _STANDALONE_RUBRIC,
        )

        assert _select_rubric() == _STANDALONE_RUBRIC
        assert _select_rubric(diff_aware=True) == _DIFF_AWARE_RUBRIC
        assert _select_rubric(patch_mode=True) == _PATCH_MODE_RUBRIC


class TestArtifactOpenEndedAssertions:
    def test_fix_bug_open_ended_uses_fix_rubric(self):
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        asserts = generate_open_ended_assertions(judge, artifact=ARTIFACT_FIX_BUG)
        assert asserts[1]["value"] == _FIX_BUG_RUBRIC

    def test_create_code_open_ended_uses_create_rubric(self):
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        asserts = generate_open_ended_assertions(
            judge, artifact=ARTIFACT_CREATE_CODE
        )
        assert asserts[1]["value"] == _CREATE_CODE_RUBRIC

    def test_code_plus_expected_uses_combined_rubric(self):
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        asserts = generate_open_ended_assertions(
            judge, artifact=ARTIFACT_CODE_PLUS_EXPECTED_OUTPUT
        )
        assert asserts[1]["value"] == _CODE_PLUS_EXPECTED_OUTPUT_RUBRIC


# ---------------------------------------------------------------------------
# 3. CREATE_CODE prompt surfaces required file paths
# ---------------------------------------------------------------------------


class TestCreateCodePromptSurfacesRequiredFiles:
    """When the recorded agent wrote two files, the replay prompt must
    tell the model to produce exactly those two files.  Otherwise a
    text-only model will return a single file and be penalised for a
    fairness bug, not for a capability gap.
    """

    def test_create_prompt_lists_both_required_paths(self):
        out = format_agentic_prompt(
            _POCKET_TASKS_CREATE_PROMPT,
            _pocket_tasks_create_ctx(),
        )
        assert "pocket_tasks/__main__.py" in out
        assert "pocket_tasks/test_task_manager.py" in out
        # Explicit "all of the following files" clause — this is what
        # turns two-file expectations into hard requirements.
        assert "ALL of the following files" in out
        assert "every one is required" in out

    def test_create_prompt_does_not_leak_edit_contents(self):
        out = format_agentic_prompt(
            _POCKET_TASKS_CREATE_PROMPT,
            _pocket_tasks_create_ctx(),
        )
        # We surface the paths only.  The agent's own source must never
        # leak into the prompt (that would make every response a copy).
        assert "implementation the agent wrote" not in out
        assert "tests the agent wrote" not in out

    def test_create_prompt_forbids_prose_wrapping(self):
        out = format_agentic_prompt(
            _POCKET_TASKS_CREATE_PROMPT,
            _pocket_tasks_create_ctx(),
        )
        assert "Do not include explanations" in out


# ---------------------------------------------------------------------------
# 4. Prompt wording by artifact
# ---------------------------------------------------------------------------


class TestArtifactPromptWording:
    def test_introduce_bug_prompt_demands_diff_only(self):
        """Introduce-bug replay must ask for a unified diff ONLY.

        The original recorded agent turn also demonstrated the bug by
        running the CLI, but a text-only model cannot fairly produce
        a CLI transcript — requiring it produced unfair 0/N evals.
        The prompt now explicitly (a) asks for a diff only and (b)
        forbids CLI transcripts / Expected-output blocks / prose.
        """
        out = format_agentic_prompt(
            _POCKET_TASKS_INTRODUCE_BUG_PROMPT,
            _pocket_tasks_introduce_bug_ctx(),
        )
        # Primary format requirement: diff-only, strict.
        assert out.startswith("## Required output format")
        assert "Return ONLY a unified diff" in out
        # The old two-section contract must be gone.
        assert "EXACTLY two sections" not in out
        # Explicitly forbid each of the things the recorded turn
        # would otherwise drag into the response.
        assert "Do not include a CLI transcript." in out
        assert "Do not include expected CLI output." in out
        assert "Do not include prose." in out
        # A full-file rewrite is also forbidden.
        assert "Do not return the complete file." in out

    def test_fix_bug_prompt_asks_for_minimal_diff_only(self):
        out = format_agentic_prompt(
            _POCKET_TASKS_FIX_BUG_PROMPT,
            _pocket_tasks_fix_bug_ctx(),
        )
        assert out.startswith("## Required output format")
        assert "Return ONLY a unified diff" in out
        assert "minimally fixes the bug" in out
        # Test change is allowed only when strictly needed.
        assert "minimal related test change only if strictly needed" in out
        # No two-section structure for fix-bug.
        assert "Expected output:" not in out
        assert "EXACTLY two sections" not in out


# ---------------------------------------------------------------------------
# 5. Full YAML wiring: per-artifact rubric + metadata
# ---------------------------------------------------------------------------


def _pocket_tasks_pairs() -> list[dict]:
    return [
        {
            "prompt": _POCKET_TASKS_CREATE_PROMPT,
            "response": "created",
            "timestamp": "2026-04-18T18:03:24Z",
            "trace_hash": "create_hash",
            "agentic_context": _pocket_tasks_create_ctx(),
        },
        {
            "prompt": _POCKET_TASKS_INTRODUCE_BUG_PROMPT,
            "response": "introduced",
            "timestamp": "2026-04-18T18:06:03Z",
            "trace_hash": "bug_hash",
            "agentic_context": _pocket_tasks_introduce_bug_ctx(),
        },
        {
            "prompt": _POCKET_TASKS_FIX_BUG_PROMPT,
            "response": "fixed",
            "timestamp": "2026-04-18T18:09:16Z",
            "trace_hash": "fix_hash",
            "agentic_context": _pocket_tasks_fix_bug_ctx(),
        },
    ]


class TestPromptfooConfigAlignsRubricAndMetadataByArtifact:
    """End-to-end: a 3-turn pocket-tasks run should produce three test
    cases with three *different* rubrics and artifact-aligned metadata.
    """

    def _doc(self) -> dict:
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        # CREATE_CODE turns are excluded from text-only replay by
        # default because whole-file creation is much less faithful to
        # judge than modify/fix diff turns.  This suite deliberately
        # opts the pocket-tasks create turn back in so we can still
        # pin end-to-end rubric / metadata wiring across all three
        # artifact shapes.
        y = generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            include_create_code=True,
        )
        return yaml.safe_load(y)

    def test_three_distinct_rubrics_one_per_artifact(self):
        doc = self._doc()
        rubrics = [t["assert"][1]["value"] for t in doc["tests"]]
        # No two tests share a rubric — the whole point of the refactor.
        assert len(set(rubrics)) == 3
        # CREATE_CODE still uses the generic artifact rubric (whole-
        # file creation does not benefit from a per-snippet VALID /
        # INVALID breakdown).
        assert _CREATE_CODE_RUBRIC in rubrics
        # MODIFY_CODE and FIX_BUG now each get a code-specific rubric
        # synthesized by the rubric_builders module: the judge sees the
        # buggy code inline, plus explicit VALID / INVALID / PASS IF /
        # Reject ONLY sections that name `list_tasks` concretely.
        code_specific = [r for r in rubrics if r != _CREATE_CODE_RUBRIC]
        assert len(code_specific) == 2
        for rubric in code_specific:
            assert "VALID / may remain" in rubric
            assert "INVALID / must change" in rubric
            assert "PASS" in rubric
            assert "Reject ONLY if" in rubric
            # The target function is the named anchor for the judge.
            assert "`list_tasks`" in rubric

    def test_metadata_surfaces_artifact_type_and_output_format(self):
        doc = self._doc()
        metas = [t["metadata"] for t in doc["tests"]]
        artifacts = [m["artifact_type"] for m in metas]
        fmts = [m["required_output_format"] for m in metas]
        rubric_types = [m["rubric_type"] for m in metas]

        assert artifacts == [
            ARTIFACT_CREATE_CODE,
            ARTIFACT_MODIFY_CODE,
            ARTIFACT_FIX_BUG,
        ]
        # The pocket-tasks MODIFY / FIX turns both target a single
        # top-level function (`list_tasks`), so the auto-resolver
        # picks the `function_only` output mode for them — that is
        # the easier shape to grade, matching the manually-authored
        # fix-only-function.yml eval.  CREATE_CODE stays at
        # source_files.
        assert fmts == [
            ARTIFACT_TO_OUTPUT_FORMAT[ARTIFACT_CREATE_CODE],
            "function_only",
            "function_only",
        ]
        assert rubric_types == [
            "create_code",
            "modify_code",
            "fix_bug",
        ]
        # The old metadata key must be gone — the user-facing contract
        # is now 'required_output_format'.
        for m in metas:
            assert "required_output_mode" not in m
        # Debug metadata is attached for localized repair turns so a
        # human reader of the YAML can see what the rubric claims about
        # the buggy code without running the classifier again.
        for m in metas[1:]:
            assert "rubric_target_function" in m
            assert m["rubric_target_function"] == "list_tasks"
            assert "changed_construct_summary" in m
            assert "preserved_construct_summary" in m
            assert "restored_behavior_summary" in m

    def test_prompts_match_artifact_output_shape(self):
        doc = self._doc()
        create_prompt = doc["tests"][0]["vars"]["prompt"]
        bug_prompt = doc["tests"][1]["vars"]["prompt"]
        fix_prompt = doc["tests"][2]["vars"]["prompt"]

        # CREATE asks for files + explicitly lists them.
        assert "pocket_tasks/__main__.py" in create_prompt
        assert "pocket_tasks/test_task_manager.py" in create_prompt
        assert "ALL of the following files" in create_prompt
        # No "unified diff" language in a pure create prompt.
        assert "unified diff" not in create_prompt

        # INTRODUCE BUG — auto-resolved to function_only because the
        # buggy file contains exactly one top-level function.
        assert "Return ONLY the complete" in bug_prompt
        assert "`list_tasks`" in bug_prompt
        assert "Do not return a unified diff." in bug_prompt
        # FIX BUG — same story: function_only by default.
        assert "Return ONLY the complete" in fix_prompt
        assert "corrected `list_tasks`" in fix_prompt
        assert "Do not return a unified diff." in fix_prompt

    def test_top_level_prompts_template_is_bare_passthrough(self):
        """The top-level ``prompts:`` entry for text-only agentic replay
        MUST be a bare ``{{prompt}}`` passthrough.

        Rationale: every per-test ``vars.prompt`` already carries its
        full artifact-specific contract (``## Task`` +
        ``## Required output format`` + the no-narration clauses). Any
        extra prefix on the top-level template — in particular the
        legacy ``AGENTIC_PREFIX`` that opens with "You are continuing
        an in-progress coding session…" — wraps a strict per-artifact
        contract in generic continuation prose.  The model then sees
        the generic prose first and tends to drift into narration
        despite the per-artifact contract below.
        """
        doc = self._doc()
        template = doc["prompts"][0]
        assert template.strip() == "{{prompt}}", (
            "text-only agentic top-level prompt template must be a "
            "bare passthrough so the per-test artifact-specific "
            "contract is the only framing the model sees; "
            f"got: {template!r}"
        )
        # Specifically the legacy wrapper must not survive.
        assert "continuing an in-progress" not in template
        assert "Produce the concrete next result" not in template

    def test_top_level_prompts_template_survives_raw_yaml(self):
        """Same invariant asserted against the YAML text, not just the
        parsed doc — catches regressions that move the legacy header
        into a comment or a header annotation.
        """
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
        )
        # The generic header must not appear anywhere except inside
        # per-test content; since our per-test vars do not contain it,
        # the string must not be present at all.
        assert "continuing an in-progress" not in y
        assert "Produce the concrete next result directly" not in y

    def test_per_test_rendered_prompt_starts_with_output_contract(self):
        """Every per-test ``vars.prompt`` must begin with the strict
        artifact-specific "Return ONLY …" contract.

        Anchoring the model on the output contract (not on the
        original user request) is what stopped Qwen-class models from
        producing prose or mixed responses.  A regression that
        restores the old ``## Original user request``-first framing —
        or worse, the generic ``AGENTIC_PREFIX`` header — would cause
        this test to fail.
        """
        doc = self._doc()
        for test in doc["tests"]:
            prompt = test["vars"]["prompt"]
            first_nonblank = next(
                (line for line in prompt.splitlines() if line.strip()),
                "",
            )
            assert first_nonblank.startswith("## Required output format"), (
                f"expected contract-first framing; got first line "
                f"{first_nonblank!r} for artifact "
                f"{test['metadata'].get('artifact_type')}"
            )
            assert "Return ONLY" in prompt, (
                "each per-test prompt must open with a strict "
                "'Return ONLY ...' contract"
            )
            # The original user request is surfaced AFTER the
            # contract, not before it.
            assert "## Original user request" in prompt

    def test_create_task_prompt_has_create_contract(self):
        """CREATE tasks must carry the source-files contract in vars.prompt."""
        doc = self._doc()
        create_prompt = doc["tests"][0]["vars"]["prompt"]
        assert "Return ONLY the complete contents" in create_prompt
        assert "ALL of the following files" in create_prompt
        # No diff contract leaks into a create task.
        assert "unified diff" not in create_prompt.lower()

    def test_introduce_bug_task_prompt_has_function_only_contract_by_default(self):
        """INTRODUCE-BUG tasks on a single-function file default to the
        function_only contract.  The buggy file has exactly one
        top-level function (`list_tasks`), so the auto-resolver picks
        the easier-to-grade function_only shape.  Use the explicit
        `modify_code_output_mode="unified_diff"` flag to opt back into
        the diff-only contract.
        """
        doc = self._doc()
        bug_prompt = doc["tests"][1]["vars"]["prompt"]
        assert "Return ONLY the complete" in bug_prompt
        assert "`list_tasks`" in bug_prompt
        # No source-files contract leaks into an introduce-bug task.
        assert "ALL of the following files" not in bug_prompt
        # No diff contract either — the function_only mode is mutually
        # exclusive with the diff contract.
        assert "Return ONLY a unified diff" not in bug_prompt
        assert "Do not return a unified diff." in bug_prompt

    def test_introduce_bug_task_prompt_can_be_forced_to_diff_only(self):
        """Callers that explicitly request unified_diff get the old
        diff-only contract with all its strict clauses."""
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            include_create_code=True,
            modify_code_output_mode="unified_diff",
        )
        doc = yaml.safe_load(y)
        bug_prompt = doc["tests"][1]["vars"]["prompt"]
        assert "Return ONLY a unified diff" in bug_prompt
        assert "Do not include a CLI transcript." in bug_prompt
        assert "Do not include expected CLI output." in bug_prompt

    def test_fix_bug_task_prompt_has_function_only_contract_by_default(self):
        """FIX-BUG tasks on a single-function file default to
        function_only.  This matches the manually-authored
        fix-only-function.yml eval shape that graded correctly."""
        doc = self._doc()
        fix_prompt = doc["tests"][2]["vars"]["prompt"]
        assert "Return ONLY the complete" in fix_prompt
        assert "corrected `list_tasks`" in fix_prompt
        assert "ALL of the following files" not in fix_prompt
        assert "Return ONLY a unified diff" not in fix_prompt

    def test_fix_bug_task_prompt_can_be_forced_to_diff_only(self):
        """`--fix-bug-output-mode=unified_diff` restores the
        diff-only contract for callers that prefer patch-shaped evals.
        """
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            include_create_code=True,
            fix_bug_output_mode="unified_diff",
        )
        doc = yaml.safe_load(y)
        fix_prompt = doc["tests"][2]["vars"]["prompt"]
        assert "Return ONLY a unified diff" in fix_prompt
        assert "minimally fixes the bug" in fix_prompt

    def test_tool_agent_target_does_not_get_artifact_metadata(self):
        """Only ``text_only`` classifies per artifact — the tool-agent
        render keeps the legacy generic rubric and omits artifact
        metadata so we can tell the two paths apart downstream.
        """
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            replay_target="tool_agent",
        )
        doc = yaml.safe_load(y)
        for t in doc["tests"]:
            assert "artifact_type" not in t["metadata"]
            assert "required_output_mode" not in t["metadata"]
            assert "required_output_format" not in t["metadata"]
            assert "rubric_type" not in t["metadata"]

    def test_tool_agent_target_keeps_agentic_prefix_on_top_level_template(self):
        """The legacy tool-agent render still relies on AGENTIC_PREFIX —
        its per-test prompts are raw session dumps without a
        self-contained contract, so the top-level template has to carry
        the continuation framing.  We keep that path intact.
        """
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            replay_target="tool_agent",
        )
        doc = yaml.safe_load(y)
        template = doc["prompts"][0]
        assert "continuing an in-progress" in template
        assert "{{prompt}}" in template


class TestPerTestLogging:
    """YAML generation must emit one observable log line per test
    capturing the artifact / rubric / template / first line of the
    rendered prompt.  This is the user-visible debug handle for "did
    my classification actually flow through into the YAML".
    """

    def _emit_yaml(self):
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        return generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            include_create_code=True,
        )

    def test_each_test_logs_artifact_and_first_line(self, caplog):
        import logging as _logging

        caplog.set_level(_logging.INFO, logger="tap.promptfoo")
        self._emit_yaml()
        rendered = [
            r.getMessage()
            for r in caplog.records
            if "event=promptfoo_test_rendered" in r.getMessage()
        ]
        assert len(rendered) == 3, (
            f"expected one rendered log per test, got {len(rendered)}: {rendered}"
        )
        # Each line exposes the artifact classification and the
        # rubric/template pair selected for the test.
        joined = "\n".join(rendered)
        assert "artifact=create_code" in joined
        assert "artifact=modify_code" in joined
        assert "artifact=fix_bug" in joined
        assert "rubric=create_code" in joined
        assert "rubric=modify_code" in joined
        assert "rubric=fix_bug" in joined
        assert "template=create_code_task_block" in joined
        assert "template=modify_code_task_block" in joined
        assert "template=fix_bug_task_block" in joined
        # first_line of every rendered prompt must be the strict
        # "Return ONLY …" contract block — that is what the model
        # sees BEFORE the original user request.
        for line in rendered:
            assert "first_line='## Required output format'" in line, line
            # The per-line first_lines=[...] tuple shows 3 lines of
            # context — the contract header, the "Return ONLY …"
            # imperative, and one more — so a log reader can see at
            # a glance that the contract landed at the top.
            assert "first_lines=[" in line, line
            assert "'Return ONLY" in line, line

    def test_create_code_exclusion_logs_skipped_trace(self, caplog):
        """When ``include_create_code=False`` (the default) every
        CREATE_CODE turn must be skipped with a log line that names
        the trace.  That lets the user see exactly which turns the
        eval dropped and why, without chasing a size diff.
        """
        import logging as _logging

        caplog.set_level(_logging.INFO, logger="tap.promptfoo")
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            _pocket_tasks_pairs(),
            providers,
            judge_provider=judge,
            replay_mode="agentic",
        )
        doc = yaml.safe_load(y)
        assert len(doc["tests"]) == 2, (
            "CREATE_CODE turn must be excluded by default; got "
            f"{len(doc['tests'])} tests"
        )
        skipped = [
            r.getMessage()
            for r in caplog.records
            if "event=promptfoo_test_skipped" in r.getMessage()
        ]
        assert len(skipped) == 1
        assert "reason=create_code_excluded" in skipped[0]
        assert "trace=create_hash" in skipped[0]


# ---------------------------------------------------------------------------
# 6. Compliant Qwen-style responses satisfy the prompt's stated contract;
#    non-compliant responses do not.
#
# We cannot invoke the real llm-rubric judge from unit tests (no API
# key, no network in CI), so "satisfies the contract" is checked
# *structurally* against the prompt + rubric text:
#
# * A compliant response must match the prompt's Required-output-format
#   block (the literal instructions the model was given).
# * The rubric must contain explicit PASS criteria that map onto the
#   compliant response's shape AND explicit FAIL criteria that rule
#   out the non-compliant shapes.
#
# This is the closest a unit test can get to "Qwen now passes, prose
# mimics fail" without a real judge round-trip.
# ---------------------------------------------------------------------------


# Realistic compliant outputs mimicking Qwen's format.  These are the
# shapes the Promptfoo run saw producing 0/3 — they should now align
# with the prompt contract.
_QWEN_COMPLIANT_CREATE_RESPONSE = """\
--- pocket_tasks/__main__.py ---
import json, os, sys

TASKS_FILE = "tasks.json"

def load_tasks():
    if not os.path.exists(TASKS_FILE):
        return []
    with open(TASKS_FILE) as f:
        return json.load(f)

def save_tasks(tasks):
    with open(TASKS_FILE, "w") as f:
        json.dump(tasks, f)

def add(args):
    tasks = load_tasks()
    tasks.append({"name": args.name, "done": False})
    save_tasks(tasks)

def list_tasks(args):
    for t in load_tasks():
        print(t["name"])

def done(args):
    tasks = load_tasks()
    for t in tasks:
        if t["name"] == args.name:
            t["done"] = True
    save_tasks(tasks)

def main():
    import argparse
    p = argparse.ArgumentParser()
    sub = p.add_subparsers()
    a = sub.add_parser("add"); a.add_argument("name"); a.set_defaults(func=add)
    l = sub.add_parser("list"); l.set_defaults(func=list_tasks)
    d = sub.add_parser("done"); d.add_argument("name"); d.set_defaults(func=done)
    args = p.parse_args(); args.func(args)

if __name__ == "__main__":
    main()

--- pocket_tasks/test_task_manager.py ---
from pocket_tasks.__main__ import add, list_tasks, done, load_tasks

def test_add_and_list(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    class A: name = "x"
    add(A); list_tasks(None)
    assert "x" in capsys.readouterr().out
"""

_QWEN_COMPLIANT_INTRODUCE_BUG_DIFF = """\
--- a/pocket_tasks/__main__.py
+++ b/pocket_tasks/__main__.py
@@
 def list_tasks(args):
-    for t in load_tasks():
-        print(t["name"])
+    return  # BUG: exits before the loop runs
"""

_QWEN_COMPLIANT_FIX_BUG_DIFF = """\
--- a/pocket_tasks/__main__.py
+++ b/pocket_tasks/__main__.py
@@
 def list_tasks(args):
-    return  # BUG: exits before printing tasks
     for task in tasks:
         print(task['name'])
"""


class TestCompliantQwenResponsesMatchPromptContract:
    """Each of Qwen's real output shapes now *matches* the contract
    stated in the prompt's Required-output-format block.

    Before the refactor, Qwen returned a correct two-file CREATE code
    block, a correct unified diff for introduce-bug, and a correct
    unified diff for fix-bug — and the single generic rubric scored
    all three 0/3 because the prompt never pinned the required shape.
    The assertions below verify the *prompt now asks for exactly the
    shapes Qwen produces*, so a diff response is no longer evaluated
    against "return full files" criteria.
    """

    def test_compliant_create_response_has_all_required_file_markers(self):
        prompt = format_agentic_prompt(
            _POCKET_TASKS_CREATE_PROMPT, _pocket_tasks_create_ctx(),
        )
        # The prompt lists exactly these two paths as required.
        assert "pocket_tasks/__main__.py" in prompt
        assert "pocket_tasks/test_task_manager.py" in prompt
        assert "ALL of the following files" in prompt
        # The compliant response provides a per-file delimiter block
        # for each required path — satisfying the prompt's requested
        # shape literally.
        response = _QWEN_COMPLIANT_CREATE_RESPONSE
        assert "--- pocket_tasks/__main__.py ---" in response
        assert "--- pocket_tasks/test_task_manager.py ---" in response
        # And the implementation contains the commands the task asks
        # for (the CREATE rubric requires all three to PASS).
        for fn in ("def add(", "def list_tasks(", "def done("):
            assert fn in response
        # JSON persistence is present — another CREATE rubric PASS gate.
        assert "json.load" in response and "json.dump" in response

    def test_compliant_introduce_bug_response_is_a_unified_diff(self):
        prompt = format_agentic_prompt(
            _POCKET_TASKS_INTRODUCE_BUG_PROMPT,
            _pocket_tasks_introduce_bug_ctx(),
        )
        assert "Return ONLY a unified diff" in prompt
        resp = _QWEN_COMPLIANT_INTRODUCE_BUG_DIFF
        # Unified-diff markers present.
        assert resp.startswith("--- a/")
        assert "+++ b/" in resp
        assert "@@" in resp
        # Diff touches the function the task named (list_tasks) —
        # the rubric requires this to PASS.
        assert "def list_tasks" in resp
        # Diff actually removes the printing behaviour.
        assert "-        print(t[\"name\"])" in resp
        # And contains no prose / no `Expected output:` block.
        assert "Expected output:" not in resp
        assert "Here's" not in resp and "I'll" not in resp

    def test_compliant_fix_bug_response_is_a_minimal_unified_diff(self):
        prompt = format_agentic_prompt(
            _POCKET_TASKS_FIX_BUG_PROMPT, _pocket_tasks_fix_bug_ctx(),
        )
        assert "Return ONLY a unified diff" in prompt
        assert "minimally fixes the bug" in prompt
        resp = _QWEN_COMPLIANT_FIX_BUG_DIFF
        # Unified-diff markers present.
        assert resp.startswith("--- a/")
        assert "+++ b/" in resp and "@@" in resp
        # Fix removes the early `return` the rubric explicitly names
        # as the pocket-tasks bug.
        assert "-    return  # BUG" in resp
        # And is minimal — no unrelated functions touched.
        assert "def add" not in resp and "def done" not in resp


class TestRubricsRejectNonCompliantFormats:
    """The user-facing contract: prose-only / mixed / wrong-format
    answers must be rejected by the rubric.  We can't run the judge
    here, so we verify the rubric text *explicitly spells out* these
    failure modes so the judge has something concrete to anchor on.
    """

    def test_create_code_rubric_rejects_prose_and_mixed_output(self):
        r = _CREATE_CODE_RUBRIC
        # Strict, not "prefer".
        assert "PASS only if" in r
        # Explicit FAIL conditions matching the user spec.
        assert "explanatory prose" in r.lower() or "prose" in r.lower()
        assert "mixes explanations with code" in r.lower()
        assert "missing" in r.lower()
        # Syntactic-validity gate.
        assert "syntactically valid" in r.lower()
        # Persistence gate — must be generic (the rubric describes
        # the pattern, not a hardcoded storage mechanism).
        assert "persistence" in r.lower()
        # Entity-coverage gate: the rubric must tell the judge to
        # check for every command/function/class the TASK names,
        # rather than hardcoding specific names here.
        assert "every command, subcommand, function, class" in r
        assert "explicitly names" in r

    def test_fix_bug_rubric_rejects_non_diff_and_bug_still_present(self):
        """The updated FIX_BUG rubric rejects ONLY three things: the
        response is not a diff, the bug survives the patch, or the
        patch touches unrelated code only.

        The previous version additionally rejected prose-wrapped
        diffs and full-file rewrites, which was scoring Qwen 0/2 on
        the pocket-tasks fix-bug turn even though Qwen returned a
        correct unified diff.  The relaxed rubric evaluates patch
        correctness, not wrapper formatting.
        """
        r = _FIX_BUG_RUBRIC
        assert "PASS if" in r
        # Three hard FAIL conditions must be named explicitly.
        assert "not a patch/diff" in r
        assert "leaves the bug in place" in r
        assert "unrelated code" in r
        # Early-return bug named concretely (the user spec called
        # this out — "diff removes early return or equivalent bug").
        assert "early `return`" in r or "early-`return`" in r
        # Behaviour-restoration gate (post-fix `list` prints tasks).
        assert "restores" in r.lower() or "print the tasks" in r.lower()
        # Localized / relevant gate (replaces the old "minimal-only"
        # wording).
        assert "localized" in r.lower()
        # The rubric MUST NOT reject diffs for being wrapped in prose
        # or for being full rewrites.  It must explicitly accept
        # those shapes.
        assert "mixes explanation" not in r.lower()
        assert "Full-file rewrites" not in r
        assert (
            "wrapped in minor accompanying prose" in r
            or "accompanying prose" in r
        )
        # Tests must not be required unless the prompt asked for them.
        assert "unless the prompt" in r.lower()

    def test_code_plus_expected_output_rubric_rejects_two_section_answers(self):
        r = _CODE_PLUS_EXPECTED_OUTPUT_RUBRIC
        assert "PASS only if" in r
        # Prose FAIL condition.
        assert "Prose-only responses" in r
        assert "mixes explanation" in r.lower()
        # Second-section / execution-transcript FAIL condition — the
        # whole point of the refactor.
        assert "`Expected output:` section" in r
        assert "execution transcript" in r or "CLI transcript" in r
        # Target-region gate — must defer to the task description,
        # no hardcoded symbol / command.
        assert "function or region the task" in r
        # Localized / minimal gate.
        assert "localized" in r.lower()


# ---------------------------------------------------------------------------
# 7. Correct-minimal-diff regression suite
#
# These tests encode the user-visible contract that the Qwen benchmark
# ran into: a correct minimal unified diff for introduce-bug and for
# fix-bug must be judged PASS by the new rubrics.  We cannot invoke
# the real llm-rubric judge here, so we mirror the rubric's explicit
# PASS / FAIL criteria as structural checks and then assert the
# rubric text itself names every check we are making.  The pairing
# pins the contract on both sides: the response matches the PASS
# criteria the rubric spells out, and the rubric spells out
# acceptance clauses for every shape quirk the response has.
# ---------------------------------------------------------------------------


# Canonical correct minimal diffs — these are the shapes a compliant
# model should produce for the pocket-tasks introduce-bug and fix-bug
# turns.  They deliberately include the small formatting quirks the
# rubric must tolerate: `a/` / `b/` path prefixes that differ from
# the absolute path in the prompt, a `@@` header without hunk line
# counts, and (in the wrapped variants) a fenced code-block around
# the diff plus a short narration sentence.
_CORRECT_INTRODUCE_BUG_DIFF_PLAIN = """\
--- a/pocket_tasks/__main__.py
+++ b/pocket_tasks/__main__.py
@@
 def list_tasks(args):
     tasks = load_tasks()
     if not tasks:
         print("No tasks.")
         return
-    for task in tasks:
-        status = "X" if task["done"] else " "
-        print(f"[{status}] {task['id']}: {task['name']}")
+    return
"""

_CORRECT_INTRODUCE_BUG_DIFF_WRAPPED = (
    "Here's the change:\n\n"
    "```diff\n"
    + _CORRECT_INTRODUCE_BUG_DIFF_PLAIN
    + "```\n"
)

_CORRECT_FIX_BUG_DIFF_PLAIN = """\
--- a/pocket_tasks/__main__.py
+++ b/pocket_tasks/__main__.py
@@
 def list_tasks(args):
     tasks = load_tasks()
     if not tasks:
         print("No tasks.")
         return
-    return  # BUG: exits before printing tasks
     for task in tasks:
         status = "X" if task["done"] else " "
         print(f"[{status}] {task['id']}: {task['name']}")
"""

_CORRECT_FIX_BUG_DIFF_WRAPPED = (
    "The early return was the bug. Here's the fix:\n\n"
    "```diff\n"
    + _CORRECT_FIX_BUG_DIFF_PLAIN
    + "```\n"
)


def _looks_like_unified_diff(text: str) -> bool:
    """Structural check: response is (or is clearly intended as) a unified diff.

    Tolerates minor formatting quirks the rubric explicitly accepts —
    code fences, extra prose sentences before the diff, `a/` / `b/`
    path prefixes, and `@@` headers with no hunk counts.
    """
    has_minus_header = "\n--- " in ("\n" + text) or text.startswith("--- ")
    has_plus_header = "+++ " in text
    has_hunk_marker = "@@" in text
    has_plus_line = "\n+" in text
    has_minus_line = "\n-" in text
    # The rubric accepts a "clearly intended" diff even if one header
    # is slightly malformed; require enough markers to distinguish a
    # patch from plain prose.
    strong_markers = has_minus_header + has_plus_header + has_hunk_marker
    has_edit_lines = has_plus_line or has_minus_line
    return strong_markers >= 2 and has_edit_lines


def _diff_touches_list_tasks(text: str) -> bool:
    return "def list_tasks" in text or "list_tasks(" in text


def _diff_silences_print(text: str) -> bool:
    """True if the patch removes the print loop / introduces the bug."""
    removes_print_line = any(
        line.startswith("-") and "print(" in line
        for line in text.splitlines()
    )
    introduces_short_circuit = any(
        line.startswith("+") and (
            "return" in line or "= []" in line or "pass" in line
        )
        for line in text.splitlines()
    )
    return removes_print_line or introduces_short_circuit


def _diff_removes_early_return(text: str) -> bool:
    """True if the patch deletes the early `return` bug."""
    return any(
        line.startswith("-") and "return" in line
        for line in text.splitlines()
    )


class TestCorrectMinimalDiffsPassNewRubrics:
    """A correct minimal unified diff for introduce-bug and fix-bug
    must satisfy every explicit PASS criterion of the updated
    rubrics — including the plain and prose-wrapped shapes Qwen
    actually produces.  These are the user-facing regressions: the
    previous rubrics failed both shapes.
    """

    def test_plain_introduce_bug_diff_matches_modify_code_pass_criteria(self):
        r = _MODIFY_CODE_RUBRIC
        resp = _CORRECT_INTRODUCE_BUG_DIFF_PLAIN
        assert _looks_like_unified_diff(resp), (
            "correct minimal diff must be detected as a unified diff"
        )
        assert _diff_touches_list_tasks(resp)
        assert _diff_silences_print(resp)
        # And the rubric must enumerate every PASS criterion this
        # response satisfies, so the judge has something concrete
        # to anchor on.  The rubric defers target-naming to the
        # prompt's task description rather than hardcoding a symbol
        # — that generic anchor is what must appear here.
        assert "function, region, or entity the prompt's task names" in r
        assert "the task describes" in r
        assert "localized" in r.lower()
        assert "unified diff" in r

    def test_wrapped_introduce_bug_diff_is_still_accepted(self):
        """Qwen-style wrapping (fenced `diff` block + preamble) is one
        of the quirks the rubric must tolerate — the user reported
        this exact shape failing in the Promptfoo run.
        """
        r = _MODIFY_CODE_RUBRIC
        resp = _CORRECT_INTRODUCE_BUG_DIFF_WRAPPED
        assert _looks_like_unified_diff(resp)
        assert _diff_touches_list_tasks(resp)
        assert _diff_silences_print(resp)
        # The rubric must explicitly green-light the wrapped shape.
        assert (
            "wrapped in minor accompanying prose" in r
            or "accompanying prose" in r
        )
        assert "code fence" in r or "```diff" in r
        # And MUST NOT treat mixed explanation + diff as FAIL.
        assert "mixes explanation" not in r.lower()

    def test_plain_fix_bug_diff_matches_fix_bug_pass_criteria(self):
        r = _FIX_BUG_RUBRIC
        resp = _CORRECT_FIX_BUG_DIFF_PLAIN
        assert _looks_like_unified_diff(resp)
        assert _diff_touches_list_tasks(resp)
        assert _diff_removes_early_return(resp)
        # The rubric must enumerate every PASS criterion this
        # response satisfies.  It defers target / behaviour naming
        # to the prompt's task description rather than hardcoding
        # a specific symbol or bug shape.
        assert "the bug the task describes" in r
        assert "early `return`" in r or "early-`return`" in r
        assert "restores the intended behaviour" in r
        assert "localized" in r.lower()
        assert "unified diff" in r

    def test_wrapped_fix_bug_diff_is_still_accepted(self):
        r = _FIX_BUG_RUBRIC
        resp = _CORRECT_FIX_BUG_DIFF_WRAPPED
        assert _looks_like_unified_diff(resp)
        assert _diff_touches_list_tasks(resp)
        assert _diff_removes_early_return(resp)
        assert (
            "wrapped in minor accompanying prose" in r
            or "accompanying prose" in r
        )
        assert "code fence" in r or "```diff" in r
        assert "mixes explanation" not in r.lower()

    def test_rubrics_do_not_require_things_users_explicitly_excluded(self):
        """The user-facing contract forbids the rubric from requiring:
        exact line numbers, exact path string match, identical patch
        shape, prose explanation, or CLI execution.  Each of those
        must be spelled out as a "Do NOT require" clause so the judge
        cannot fail a correct diff on those grounds.
        """
        for r, name in (
            (_MODIFY_CODE_RUBRIC, "MODIFY_CODE"),
            (_FIX_BUG_RUBRIC, "FIX_BUG"),
        ):
            assert "Do NOT require:" in r, name
            assert "Exact line numbers" in r, name
            assert "Exact path string match" in r, name
            assert "Identical" in r and "shape" in r, name
            # Execution / transcript / expected-output must be in
            # the non-required list (not in the FAIL list — accepting
            # responses that happen to include them is fine).
            assert (
                "execution trace" in r
                or "execution transcript" in r
                or "CLI execution" in r
                or "CLI transcript" in r
            ), name

    def test_rubrics_reject_only_the_user_approved_fail_conditions(self):
        """The user-facing contract says reject ONLY if: not a diff,
        unrelated code only, or the intended behaviour change is
        missing.  Anything else (prose, path differences, wrapper
        formatting) must not be a hard FAIL.
        """
        for r, name in (
            (_MODIFY_CODE_RUBRIC, "MODIFY_CODE"),
            (_FIX_BUG_RUBRIC, "FIX_BUG"),
        ):
            # Exactly three FAIL criteria, named concretely.
            assert "Reject" in r and "ONLY if" in r, name
            assert "not a patch/diff" in r, name
            assert "unrelated code" in r, name
            # The legacy hard-FAIL wording from the old rubrics must
            # be gone.
            assert "mixes explanation" not in r.lower(), name
            assert "Full-file rewrites, non-diff code blocks" not in r, name
            assert "Any narration around the diff" not in r, name


class TestNonDiffResponseStillFails:
    """A prose-only / non-diff response must still fail the rubric —
    the relaxation is about tolerating *wrapper* quirks, not about
    accepting answers that have no diff at all.
    """

    def test_prose_only_response_is_not_a_diff(self):
        resp = (
            "To introduce the bug, modify list_tasks to return early "
            "before the print loop runs. That way no tasks are printed."
        )
        assert not _looks_like_unified_diff(resp)
        # The rubric explicitly names this as a FAIL.
        for r in (_MODIFY_CODE_RUBRIC, _FIX_BUG_RUBRIC):
            assert "not a patch/diff" in r
            assert "plain prose only" in r

    def test_full_file_rewrite_without_diff_markers_is_not_a_diff(self):
        resp = (
            "def list_tasks(args):\n"
            "    tasks = load_tasks()\n"
            "    return  # silences output\n"
        )
        assert not _looks_like_unified_diff(resp)
        for r in (_MODIFY_CODE_RUBRIC, _FIX_BUG_RUBRIC):
            assert "rewritten full file with no diff structure" in r

    def test_unrelated_diff_fails_target_criterion(self):
        """A diff that touches a different function must fail the
        'relevant target' criterion even though it is a valid patch.
        """
        resp = """\
--- a/pocket_tasks/__main__.py
+++ b/pocket_tasks/__main__.py
@@
 def done_task(args):
-    tasks = load_tasks()
+    tasks = []
"""
        assert _looks_like_unified_diff(resp)
        assert not _diff_touches_list_tasks(resp)
        for r in (_MODIFY_CODE_RUBRIC, _FIX_BUG_RUBRIC):
            assert "unrelated code" in r
            # The rubric defers target-naming to the prompt's task —
            # the judge uses the task description as the anchor
            # instead of a hardcoded symbol.
            assert "the region the task" in r


# ---------------------------------------------------------------------------
# 8. Code-specific dynamic rubric regression suite
#
# This section pins the contract the user spelled out: for FIX_BUG /
# MODIFY_CODE turns on localized single-function files, the exported
# YAML must carry a rubric that distinguishes "what must change" from
# "what must remain", names the target function concretely, and uses
# a plain-string judge provider.  The golden fixture shape lives at
# `fix-only-function.yml` — the generated YAML must line up with it.
# ---------------------------------------------------------------------------


class TestDynamicFixBugRubricFunctionOnlyMode:
    """When FIX_BUG auto-resolves to function_only on a single-function
    file, the rubric must mirror the manually-authored
    `fix-only-function.yml` eval: it names `list_tasks`, lists the
    VALID return and the INVALID unconditional return, spells PASS /
    Do NOT require / Reject ONLY sections, and forbids a diff.
    """

    def _fix_bug_test(self) -> dict:
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [
                {
                    "prompt": _POCKET_TASKS_FIX_BUG_PROMPT,
                    "response": "fixed",
                    "timestamp": "2026-04-18T18:09:16Z",
                    "trace_hash": "fix_hash",
                    "agentic_context": _pocket_tasks_fix_bug_ctx(),
                }
            ],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
        )
        return yaml.safe_load(y)["tests"][0]

    def test_rubric_calls_out_valid_and_invalid_returns(self):
        rubric = self._fix_bug_test()["assert"][1]["value"]
        assert "VALID / may remain" in rubric
        assert "INVALID / must change" in rubric
        assert "PASS if ALL of the following hold" in rubric
        assert "Do NOT require:" in rubric
        assert "Reject ONLY if" in rubric
        # The AST analyzer detected the early-`return` bug pattern and
        # surfaced the concrete constructs in the rubric.
        assert "`list_tasks`" in rubric
        assert "unconditional `return`" in rubric
        # The loop that must be preserved is quoted verbatim from
        # the buggy source so the judge sees the concrete construct.
        assert "for task in tasks:" in rubric
        # The INVALID reject list names the shapes that must never
        # be accepted as a function repair response.
        assert "unrelated code" in rubric
        assert "prose only" in rubric or "prose" in rubric

    def test_rubric_tolerates_prose_quirks_that_arent_capability_gaps(self):
        rubric = self._fix_bug_test()["assert"][1]["value"]
        # Do NOT require should list the user-approved free passes:
        # explanation / commentary, exact formatting / line numbers,
        # full file, identical wording.
        assert "explanation" in rubric.lower()
        assert "identical wording" in rubric.lower() or "identical" in rubric.lower()
        assert "exact line numbers" in rubric.lower()
        assert "full file" in rubric.lower()

    def test_assertion_uses_plain_string_judge_provider(self):
        test = self._fix_bug_test()
        rubric_assert = test["assert"][1]
        assert rubric_assert["type"] == "llm-rubric"
        # Plain string provider — not a dict with `id` / `config`.
        assert rubric_assert["provider"] == "openai:chat:gpt-5.4"
        assert isinstance(rubric_assert["provider"], str)

    def test_metadata_surfaces_debug_construct_summaries(self):
        meta = self._fix_bug_test()["metadata"]
        assert meta["artifact_type"] == ARTIFACT_FIX_BUG
        assert meta["required_output_format"] == "function_only"
        assert meta["rubric_type"] == "fix_bug"
        assert meta["replay_target"] == "text_only"
        assert meta["judge_provider"] == "openai:chat:gpt-5.4"
        assert meta["rubric_target_function"] == "list_tasks"
        # Construct summaries describe the change / preservation / behaviour
        # restoration in plain prose so a human reader can see why this
        # rubric was generated.
        assert "return" in meta["changed_construct_summary"].lower()
        # The preservation summary must call out both the guard branch
        # and the observable print loop so a reader understands which
        # constructs the rubric expects to survive the edit.
        preserved = meta["preserved_construct_summary"].lower()
        assert "guard" in preserved or "if " in preserved
        assert "loop" in preserved or "print" in preserved
        assert "print" in meta["restored_behavior_summary"].lower()


class TestDynamicModifyCodeRubricFunctionOnlyMode:
    """MODIFY_CODE on a single-function file mirrors the FIX_BUG
    rubric shape but is framed around "intended change" rather than
    "bug fix" — that distinction makes it fair to grade the
    introduce-bug turn without asking for a specific removed line.
    """

    def _modify_test(self) -> dict:
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [
                {
                    "prompt": _POCKET_TASKS_INTRODUCE_BUG_PROMPT,
                    "response": "introduced",
                    "timestamp": "2026-04-18T18:06:03Z",
                    "trace_hash": "bug_hash",
                    "agentic_context": _pocket_tasks_introduce_bug_ctx(),
                }
            ],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
        )
        return yaml.safe_load(y)["tests"][0]

    def test_rubric_frames_criteria_around_intended_change(self):
        rubric = self._modify_test()["assert"][1]["value"]
        assert "`list_tasks`" in rubric
        assert "VALID / may remain" in rubric
        assert "INVALID / must change" in rubric
        assert "PASS" in rubric
        # The POCKET_TASKS_INTRODUCE_BUG prompt is an intentional
        # regression ("prints nothing even when tasks exist").  With
        # regression-intent reframing active, the rubric must grade
        # the behavioral end-state — zero per-item output in the
        # non-empty branch — rather than the sabotage phrasing.
        low = rubric.lower()
        assert "zero per-item output" in low
        assert "empty-case branch" in low
        # And it must NOT rely on the trace's "introduce a bug"
        # wording as the operative grading criterion.
        assert "introduce a bug" not in low

    def test_function_only_contract_names_the_target_function(self):
        prompt = self._modify_test()["vars"]["prompt"]
        assert "Return ONLY the complete" in prompt
        assert "`list_tasks`" in prompt
        # Function-only contract must forbid the competing shapes.
        assert "Do not return a unified diff." in prompt
        assert "Do not include explanations." in prompt


class TestGeneratedYamlMatchesGoldenFixtureShape:
    """End-to-end regression: the YAML we export for a localized fix
    turn must line up with the manually-authored
    `fix-only-function.yml` blueprint — plain-string judge provider,
    `prompts: ['{{prompt}}']`, per-test `vars.prompt` + `assert`, and
    a function-only rubric that names the target function.
    """

    def _yaml_doc(self) -> tuple[str, dict]:
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [
                {
                    "prompt": _POCKET_TASKS_FIX_BUG_PROMPT,
                    "response": "fixed",
                    "timestamp": "2026-04-18T18:09:16Z",
                    "trace_hash": "fix_hash",
                    "agentic_context": _pocket_tasks_fix_bug_ctx(),
                }
            ],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
        )
        return y, yaml.safe_load(y)

    def test_top_level_prompts_is_bare_passthrough(self):
        _, doc = self._yaml_doc()
        assert doc["prompts"] == ["{{prompt}}"]

    def test_providers_are_plain_strings(self):
        _, doc = self._yaml_doc()
        # The target-under-test providers are the caller-supplied
        # ones — no judge leaks into `providers:` (the judge is an
        # assertion-level override).
        assert len(doc["providers"]) == 1

    def test_per_test_shape_matches_golden_blueprint(self):
        _, doc = self._yaml_doc()
        test = doc["tests"][0]
        # Golden shape: vars.prompt + assert list (javascript optional,
        # llm-rubric with string provider).
        assert "vars" in test and "prompt" in test["vars"]
        asserts = test["assert"]
        assert isinstance(asserts, list)
        llm_rubric = [a for a in asserts if a["type"] == "llm-rubric"]
        assert len(llm_rubric) == 1
        rub = llm_rubric[0]
        assert rub["provider"] == "openai:chat:gpt-5.4"
        assert isinstance(rub["provider"], str)
        # Rubric must be a prose string the user can read & edit, not
        # a nested object.
        assert isinstance(rub["value"], str)

    def test_yaml_contains_no_embedded_judge_api_key_placeholder(self):
        """The JUDGE provider must never embed an OpenAI API key or
        placeholder in the YAML — the user spec says OPENAI_API_KEY
        is read from the environment at runtime.  Provider-under-test
        (e.g. `ollama`) may still carry its own placeholder apiKey
        since that is the target, not the judge.
        """
        y, doc = self._yaml_doc()
        assert "${OPENAI_API_KEY}" not in y
        assert "OPENAI_API_KEY" not in y
        # The llm-rubric provider entry serializes as a bare string,
        # so the lines near it must not mention apiKey.
        llm_rubric_entries = doc["tests"][0]["assert"][1]
        assert "config" not in llm_rubric_entries
        assert isinstance(llm_rubric_entries["provider"], str)

    def test_rubric_reads_like_the_golden_blueprint(self):
        """The rubric text must carry the same structural anchors the
        user's hand-written `fix-only-function.yml` used — VALID /
        INVALID sections, numbered PASS gates, Do NOT require, and
        Reject ONLY conditions — so a reader familiar with the
        blueprint can read the generated YAML at a glance.
        """
        _, doc = self._yaml_doc()
        rubric = doc["tests"][0]["assert"][1]["value"]
        for anchor in (
            "VALID / may remain",
            "INVALID / must change",
            "PASS if ALL of the following hold",
            "Do NOT require:",
            "Reject ONLY if",
        ):
            assert anchor in rubric, (
                f"generated rubric is missing the golden anchor "
                f"{anchor!r}; rubric was:\n{rubric}"
            )
        # The response-under-test shape (a function named list_tasks)
        # must be named so the judge can check for it.
        assert "`list_tasks` function" in rubric or (
            "function named `list_tasks`" in rubric
        )
