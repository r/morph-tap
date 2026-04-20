"""Tests for LLM-based rubric refinement."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
import yaml
from click.testing import CliRunner

from tap.cli import cli
from tap.promptfoo import (
    build_judge_provider,
    generate_promptfoo_config,
    parse_provider,
)
from tap.replay import (
    OUTPUT_FORMAT_PROHIBITIONS,
    output_format_prohibitions,
)
from tap.rubric_refiner import (
    DEFAULT_REFINEMENT_MODEL,
    RubricCache,
    _build_refinement_user_prompt,
    _rubric_cache_key,
    _strip_markdown_fences,
    refine_rubric,
)


# ---------------------------------------------------------------------------
# Fixtures — pocket-tasks style FIX_BUG context mirrors the scenario the
# artifact-specific evaluation suite uses, so the refinement pipeline is
# exercised against realistic input shapes.
# ---------------------------------------------------------------------------


_FIX_BUG_PROMPT = "Fix the bug in the `list` command."
_FIX_BUG_CTX = {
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
}


def _fix_bug_pair() -> dict:
    return {
        "prompt": _FIX_BUG_PROMPT,
        "response": "fixed",
        "timestamp": "2026-04-18T18:09:16Z",
        "trace_hash": "fix_hash",
        "agentic_context": _FIX_BUG_CTX,
    }


# ---------------------------------------------------------------------------
# 1. refine_rubric direct behaviour — fallback, success, caching.
# ---------------------------------------------------------------------------


class _RecordingClient:
    """Fake OpenAI client that records calls and returns a canned reply."""

    def __init__(self, reply: str = "REFINED RUBRIC TEXT") -> None:
        self.reply = reply
        self.calls: list[dict] = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.reply


class TestRefineRubricFallbacks:
    def test_missing_api_key_returns_draft_unchanged(self, tmp_path, monkeypatch):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient()

        refined, was_refined = refine_rubric(
            "prompt",
            "code",
            "DRAFT",
            "fix_bug",
            cache=cache,
            client=client,
        )

        assert (refined, was_refined) == ("DRAFT", False)
        assert client.calls == [], "client must not be called without API key"

    def test_empty_draft_is_returned_as_is(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient()

        refined, was_refined = refine_rubric(
            "prompt",
            "code",
            "   ",
            "fix_bug",
            cache=cache,
            client=client,
        )

        assert (refined, was_refined) == ("   ", False)
        assert client.calls == []

    def test_network_failure_falls_back_to_draft(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)

        def _boom(**_kwargs):
            raise RuntimeError("network down")

        refined, was_refined = refine_rubric(
            "prompt",
            "code",
            "DRAFT",
            "fix_bug",
            cache=cache,
            client=_boom,
        )
        assert (refined, was_refined) == ("DRAFT", False)


class TestRefineRubricSuccessPath:
    def test_returns_refined_text_and_caches(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient(reply="NEW RUBRIC BODY")

        refined, was_refined = refine_rubric(
            "fix the list command",
            "def list_tasks(): ...",
            "DRAFT",
            "fix_bug",
            cache=cache,
            client=client,
        )
        assert was_refined is True
        assert refined == "NEW RUBRIC BODY"
        # Cache was populated.
        key = _rubric_cache_key(
            prompt="fix the list command",
            code_context="def list_tasks(): ...",
            draft_rubric="DRAFT",
            artifact_type="fix_bug",
            model=DEFAULT_REFINEMENT_MODEL,
        )
        assert (tmp_path / f"{key}.txt").read_text() == "NEW RUBRIC BODY"
        assert len(client.calls) == 1

    def test_second_call_with_same_inputs_is_served_from_cache(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient(reply="REFINED")

        for _ in range(3):
            refined, was_refined = refine_rubric(
                "p",
                "c",
                "DRAFT",
                "fix_bug",
                cache=cache,
                client=client,
            )
            assert (refined, was_refined) == ("REFINED", True)
        assert len(client.calls) == 1, (
            "refine_rubric must hit cache after first successful refinement"
        )

    def test_model_name_is_part_of_cache_key(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient(reply="REFINED")

        refine_rubric(
            "p", "c", "DRAFT", "fix_bug",
            model="gpt-4", cache=cache, client=client,
        )
        refine_rubric(
            "p", "c", "DRAFT", "fix_bug",
            model="gpt-5.4", cache=cache, client=client,
        )
        assert len(client.calls) == 2, (
            "different models must produce different cache keys"
        )

    def test_markdown_fences_are_stripped(self, tmp_path, monkeypatch):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient(reply="```\nRAW RUBRIC\n```")

        refined, was_refined = refine_rubric(
            "p", "c", "DRAFT", "fix_bug",
            cache=cache, client=client,
        )
        assert was_refined is True
        assert refined == "RAW RUBRIC"


class TestRubricCacheAtomicity:
    def test_put_uses_atomic_replace(self, tmp_path, monkeypatch):
        """A crash during a second ``put`` must not corrupt the first value."""
        cache = RubricCache(cache_dir=tmp_path)
        cache.put("k1", "first-value")
        assert cache.get("k1") == "first-value"

        # Simulate a crash mid-write by making os.replace fail *after* the
        # temp file has been written.  The cached entry must remain at its
        # previous value and no stray .tmp file should be left behind.
        import os as _os

        real_replace = _os.replace

        def boom(_src, _dst):
            raise OSError("simulated crash")

        monkeypatch.setattr(_os, "replace", boom)
        cache.put("k1", "should-not-land")
        monkeypatch.setattr(_os, "replace", real_replace)

        assert cache.get("k1") == "first-value"
        leftovers = [p for p in tmp_path.iterdir() if p.suffix == ".tmp"]
        assert leftovers == [], (
            f"atomic put must clean up temp files on failure, found: {leftovers}"
        )


class TestRefinementPromptShape:
    def test_user_prompt_surfaces_every_section(self):
        msg = _build_refinement_user_prompt(
            prompt="fix the bug",
            code_context="def list_tasks(): ...",
            draft_rubric="DRAFT CONTENT",
            artifact_type="fix_bug",
        )
        assert "TASK:" in msg
        assert "fix the bug" in msg
        assert "CODE CONTEXT:" in msg
        assert "def list_tasks(): ..." in msg
        assert "DRAFT RUBRIC:" in msg
        assert "DRAFT CONTENT" in msg
        assert "Return ONLY the improved rubric text" in msg
        # Negative instructions from the spec.
        assert "do not add explanations" in msg
        assert "do not include markdown fences" in msg

    def test_strip_markdown_fences_preserves_plain_text(self):
        assert _strip_markdown_fences("plain") == "plain"
        assert _strip_markdown_fences("```\nx\n```") == "x"
        assert _strip_markdown_fences("```markdown\nx\ny\n```") == "x\ny"


# ---------------------------------------------------------------------------
# 2. generate_promptfoo_config integration — refined rubric replaces
#    the deterministic draft, YAML stays string-provider-clean, and
#    metadata carries the refinement flag.
# ---------------------------------------------------------------------------


def _yaml_doc_for_fix_bug(
    *,
    llm_refine_rubrics: bool,
    client: _RecordingClient | None,
    cache_dir: Path,
) -> dict:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
    cache = RubricCache(cache_dir=cache_dir)
    y = generate_promptfoo_config(
        [_fix_bug_pair()],
        providers,
        judge_provider=judge,
        replay_mode="agentic",
        llm_refine_rubrics=llm_refine_rubrics,
        llm_refine_client=client,
        llm_refine_cache=cache,
    )
    return yaml.safe_load(y)


class TestFlagDisablesRefinementInConfig:
    def test_no_refinement_preserves_deterministic_rubric(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="SHOULD NOT BE USED")
        doc = _yaml_doc_for_fix_bug(
            llm_refine_rubrics=False, client=client, cache_dir=tmp_path
        )
        rubric = doc["tests"][0]["assert"][1]["value"]
        assert "SHOULD NOT BE USED" not in rubric
        # The deterministic code-specific rubric shape survives.
        assert "VALID / may remain" in rubric
        assert "INVALID / must change" in rubric
        assert client.calls == [], (
            "client must not be called when llm_refine_rubrics=False"
        )

    def test_refinement_replaces_deterministic_rubric(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED CODE-AWARE RUBRIC BODY")
        doc = _yaml_doc_for_fix_bug(
            llm_refine_rubrics=True, client=client, cache_dir=tmp_path
        )
        rubric = doc["tests"][0]["assert"][1]["value"]
        assert rubric == "REFINED CODE-AWARE RUBRIC BODY"
        assert len(client.calls) == 1
        assert client.calls[0]["model"] == DEFAULT_REFINEMENT_MODEL


class TestRefinedMetadataAndProviderShape:
    def test_metadata_surfaces_rubric_refined_flag(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED")
        doc = _yaml_doc_for_fix_bug(
            llm_refine_rubrics=True, client=client, cache_dir=tmp_path
        )
        meta = doc["tests"][0]["metadata"]
        assert meta["rubric_refined"] is True
        assert meta["artifact_type"] == "fix_bug"

    def test_metadata_records_false_when_refinement_skipped(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        client = _RecordingClient()
        doc = _yaml_doc_for_fix_bug(
            llm_refine_rubrics=True, client=client, cache_dir=tmp_path
        )
        meta = doc["tests"][0]["metadata"]
        # Refinement was requested but skipped (no API key) — the
        # metadata must say so plainly for reproducibility audits.
        assert meta["rubric_refined"] is False
        # No provider call happened.
        assert client.calls == []

    def test_provider_stays_plain_string_after_refinement(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED")
        doc = _yaml_doc_for_fix_bug(
            llm_refine_rubrics=True, client=client, cache_dir=tmp_path
        )
        rubric_assert = doc["tests"][0]["assert"][1]
        assert rubric_assert["type"] == "llm-rubric"
        assert isinstance(rubric_assert["provider"], str)
        assert rubric_assert["provider"] == "openai:chat:gpt-5.4"
        # And the API key must never land in the YAML.

    def test_generated_yaml_contains_no_api_key(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-should-not-leak")
        client = _RecordingClient(reply="REFINED")
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        y = generate_promptfoo_config(
            [_fix_bug_pair()],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            llm_refine_rubrics=True,
            llm_refine_client=client,
            llm_refine_cache=RubricCache(cache_dir=tmp_path),
        )
        assert "sk-test-should-not-leak" not in y
        assert "${OPENAI_API_KEY}" not in y
        assert "apiKey" not in y.split("tests:")[1].split("metadata:")[0]


# ---------------------------------------------------------------------------
# 3. CLI surface: flag toggling + .env loading.
# ---------------------------------------------------------------------------


class TestCliEnvLoadingAndFlag:
    def test_dotenv_is_loaded_at_cli_entry(self, tmp_path, monkeypatch):
        """Placing OPENAI_API_KEY=... in a .env next to cwd must hydrate
        ``os.environ`` before any extract/summary handler runs.
        """
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("OPENAI_API_KEY", raising=False)
        (tmp_path / ".env").write_text(
            "OPENAI_API_KEY=sk-from-dotenv\n", encoding="utf-8"
        )

        runner = CliRunner()
        # Invoke a lightweight no-op path: --help on a subcommand still
        # runs the group callback, which is where load_dotenv() fires.
        result = runner.invoke(cli, ["extract", "--help"])
        assert result.exit_code == 0, result.output
        assert os.environ.get("OPENAI_API_KEY") == "sk-from-dotenv"

    def test_extract_exposes_llm_refine_flag(self):
        runner = CliRunner()
        result = runner.invoke(cli, ["extract", "--help"])
        assert result.exit_code == 0, result.output
        assert "--llm-refine-rubrics" in result.output
        assert "--no-llm-refine-rubrics" in result.output
        # Default: ON — Click renders a boolean-switch default as the
        # positive flag name.
        assert "[default: llm-refine-rubrics]" in result.output


# ---------------------------------------------------------------------------
# 4. Output-format-aware refinement — the refiner must be told which
#    output shape the prompt's output contract allows, and must not
#    demand evidence forbidden by that contract (CLI transcripts, test
#    rerun confirmations, prose, etc.).  These tests pin the
#    "rubric never contradicts the output contract" invariant.
# ---------------------------------------------------------------------------


_PROSE_EVIDENCE_MARKERS = (
    "prose",
    "explanation",
    "transcript",
    "cli",
    "demo",
    "rerun",
    "expected output",
    "root cause",
)


class TestOutputFormatProhibitionsTable:
    def test_unified_diff_forbids_transcripts_and_prose(self):
        banned = " ".join(OUTPUT_FORMAT_PROHIBITIONS["unified_diff"]).lower()
        assert "transcript" in banned
        assert "prose" in banned
        assert "rerun" in banned
        assert "expected-output" in banned

    def test_function_only_forbids_diff_markers_and_full_file(self):
        banned = " ".join(OUTPUT_FORMAT_PROHIBITIONS["function_only"]).lower()
        assert "diff" in banned
        assert "full file" in banned
        assert "prose" in banned

    def test_source_files_keeps_file_block_discipline(self):
        banned = " ".join(OUTPUT_FORMAT_PROHIBITIONS["source_files"]).lower()
        assert "diff" in banned
        assert "prose" in banned

    def test_unknown_format_returns_empty_tuple(self):
        assert output_format_prohibitions(None) == ()
        assert output_format_prohibitions("") == ()
        assert output_format_prohibitions("mystery") == ()


class TestRefinementPromptOutputFormatAwareness:
    def test_unified_diff_user_prompt_includes_hard_rule_and_format(self):
        msg = _build_refinement_user_prompt(
            prompt="Fix the bug in `list_tasks`",
            code_context="def list_tasks(): ...",
            draft_rubric="DRAFT",
            artifact_type="fix_bug",
            required_output_format="unified_diff",
            output_prohibitions=OUTPUT_FORMAT_PROHIBITIONS["unified_diff"],
        )
        assert "REQUIRED OUTPUT FORMAT:" in msg
        assert "unified_diff" in msg
        # The hard rule block must be present with at least the
        # transcript / rerun / prose prohibitions so the refiner can
        # see them verbatim.
        assert "HARD RULE" in msg
        lowered = msg.lower()
        assert "transcript" in lowered
        assert "rerun" in lowered
        assert "prose" in lowered
        # Per-format judging guidance surfaces the "inspect only the
        # diff" framing so the refiner understands what can be graded.
        assert "diff-ness" in lowered or "headers" in lowered

    def test_function_only_user_prompt_includes_diff_prohibition(self):
        msg = _build_refinement_user_prompt(
            prompt="Return the corrected function",
            code_context="def list_tasks(): ...",
            draft_rubric="DRAFT",
            artifact_type="fix_bug",
            required_output_format="function_only",
            output_prohibitions=OUTPUT_FORMAT_PROHIBITIONS["function_only"],
        )
        assert "function_only" in msg
        lowered = msg.lower()
        assert "diff" in lowered
        assert "full file" in lowered
        assert "hard rule" in lowered

    def test_user_prompt_without_format_still_renders(self):
        msg = _build_refinement_user_prompt(
            prompt="p",
            code_context="c",
            draft_rubric="d",
            artifact_type="fix_bug",
        )
        assert "REQUIRED OUTPUT FORMAT:" in msg
        # No hard-rule block when prohibitions are absent.
        assert "HARD RULE" not in msg


class TestOutputFormatAffectsCaching:
    def test_different_output_formats_produce_different_cache_keys(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient(reply="REFINED")

        refine_rubric(
            "p", "c", "DRAFT", "fix_bug",
            required_output_format="unified_diff",
            output_prohibitions=OUTPUT_FORMAT_PROHIBITIONS["unified_diff"],
            cache=cache, client=client,
        )
        refine_rubric(
            "p", "c", "DRAFT", "fix_bug",
            required_output_format="function_only",
            output_prohibitions=OUTPUT_FORMAT_PROHIBITIONS["function_only"],
            cache=cache, client=client,
        )
        assert len(client.calls) == 2, (
            "different output formats must not share a cached refinement"
        )

    def test_same_format_hits_cache_on_second_call(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        cache = RubricCache(cache_dir=tmp_path)
        client = _RecordingClient(reply="REFINED")

        for _ in range(2):
            refine_rubric(
                "p", "c", "DRAFT", "fix_bug",
                required_output_format="unified_diff",
                output_prohibitions=OUTPUT_FORMAT_PROHIBITIONS["unified_diff"],
                cache=cache, client=client,
            )
        assert len(client.calls) == 1


class TestRefineRubricForwardsOutputContract:
    def test_refiner_sees_unified_diff_contract_when_called(
        self, tmp_path, monkeypatch
    ):
        """The user prompt handed to the refiner must carry the hard
        rule block when an output contract is supplied."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED")
        refine_rubric(
            "Fix the bug.",
            "def list_tasks(): ...",
            "DRAFT",
            "fix_bug",
            required_output_format="unified_diff",
            output_prohibitions=OUTPUT_FORMAT_PROHIBITIONS["unified_diff"],
            cache=RubricCache(cache_dir=tmp_path),
            client=client,
        )
        assert len(client.calls) == 1
        user_prompt = client.calls[0]["user_prompt"]
        assert "REQUIRED OUTPUT FORMAT:" in user_prompt
        assert "unified_diff" in user_prompt
        assert "HARD RULE" in user_prompt
        lowered = user_prompt.lower()
        assert "transcript" in lowered
        assert "rerun" in lowered


# ---------------------------------------------------------------------------
# 5. End-to-end integration — generate_promptfoo_config now pipes the
#    resolved output format + its prohibitions into the refiner so
#    refined rubrics never contradict the prompt's output contract.
# ---------------------------------------------------------------------------


class TestGenerateConfigPipesOutputContract:
    def test_fix_bug_unified_diff_refiner_sees_hard_rule(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED")
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        # Force unified_diff for deterministic assertions.
        generate_promptfoo_config(
            [_fix_bug_pair()],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            llm_refine_rubrics=True,
            llm_refine_client=client,
            llm_refine_cache=RubricCache(cache_dir=tmp_path),
            fix_bug_output_mode="unified_diff",
        )
        assert len(client.calls) == 1
        user_prompt = client.calls[0]["user_prompt"]
        assert "REQUIRED OUTPUT FORMAT:" in user_prompt
        assert "unified_diff" in user_prompt
        assert "HARD RULE" in user_prompt
        lowered = user_prompt.lower()
        # The prohibitions the actual replay contract enforces.
        assert "transcript" in lowered
        assert "expected-output" in lowered
        assert "rerun" in lowered
        assert "prose" in lowered

    def test_fix_bug_function_only_refiner_sees_function_contract(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED")
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        generate_promptfoo_config(
            [_fix_bug_pair()],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            llm_refine_rubrics=True,
            llm_refine_client=client,
            llm_refine_cache=RubricCache(cache_dir=tmp_path),
            fix_bug_output_mode="function_only",
        )
        assert len(client.calls) == 1
        user_prompt = client.calls[0]["user_prompt"]
        assert "function_only" in user_prompt
        lowered = user_prompt.lower()
        # function_only forbids diff markers and full-file dumps.
        assert "diff" in lowered
        assert "full file" in lowered
        assert "hard rule" in lowered

    def test_modify_code_unified_diff_forbids_cli_demo_and_transcript(
        self, tmp_path, monkeypatch
    ):
        """Regression: the bug that motivated this change was refined
        modify_code rubrics requiring "run the CLI", "add/list demo",
        and "expected output" blocks — none of which a unified diff
        can carry.  The refiner prompt must now say so explicitly."""
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED")
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]

        modify_pair = {
            "prompt": "Introduce a bug so `list_tasks` prints nothing.",
            "response": "modified",
            "timestamp": "2026-04-18T18:09:16Z",
            "trace_hash": "mod_hash",
            "agentic_context": {
                "file_reads": [
                    {
                        "path": "pocket_tasks/__main__.py",
                        "content": (
                            "def list_tasks(args):\n"
                            "    tasks = load_tasks()\n"
                            "    for task in tasks:\n"
                            "        print(task['name'])\n"
                        ),
                    }
                ],
            },
        }
        generate_promptfoo_config(
            [modify_pair],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            llm_refine_rubrics=True,
            llm_refine_client=client,
            llm_refine_cache=RubricCache(cache_dir=tmp_path),
            modify_code_output_mode="unified_diff",
        )
        assert len(client.calls) == 1
        user_prompt = client.calls[0]["user_prompt"]
        lowered = user_prompt.lower()
        # Every prose/transcript/demo evidence must be called out as
        # forbidden so the refiner does not sneak it back into PASS.
        assert "cli transcript" in lowered or "transcript" in lowered
        assert "demo" in lowered or "add/list" in lowered
        assert "expected-output" in lowered
        assert "rerun" in lowered
        assert "prose" in lowered

    def test_refiner_user_prompt_aligns_with_replay_contract(
        self, tmp_path, monkeypatch
    ):
        """Every prohibition the refiner is told about must match a
        ``Do not …`` clause in the replay output contract for the same
        artifact.  This keeps the two in lock-step so one cannot drift
        ahead of the other."""
        from tap.replay import _output_contract_for_artifact

        monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
        client = _RecordingClient(reply="REFINED")
        judge = build_judge_provider(provider="openai", model="gpt-5.4")
        providers = [parse_provider("qwen=http://127.0.0.1:1/v1")]
        generate_promptfoo_config(
            [_fix_bug_pair()],
            providers,
            judge_provider=judge,
            replay_mode="agentic",
            llm_refine_rubrics=True,
            llm_refine_client=client,
            llm_refine_cache=RubricCache(cache_dir=tmp_path),
            fix_bug_output_mode="unified_diff",
        )
        user_prompt = client.calls[0]["user_prompt"].lower()
        contract = _output_contract_for_artifact(
            "fix_bug", ["pocket_tasks/__main__.py"],
            output_mode="unified_diff",
        ).lower()
        # Prose, CLI transcripts, full file dumps: the contract bans
        # them, and the refiner must be told to ban them too.
        for token in ("prose", "transcript", "full", "explanations"):
            if token in contract:
                assert token in user_prompt, (
                    f"refiner missing prohibition on {token!r} that the "
                    "replay output contract already bans"
                )
