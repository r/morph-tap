"""Tests for heuristic promptfoo assertions derived from original responses."""

from __future__ import annotations

import yaml

from tap.promptfoo import (
    DIFF_OUTPUT_INSTRUCTION,
    SINGLE_SHOT_PREFIX,
    _DIFF_AWARE_RUBRIC,
    _PATCH_MODE_RUBRIC,
    _STANDALONE_RUBRIC,
    _select_rubric,
    build_judge_provider,
    build_ollama_provider,
    generate_assertions,
    generate_open_ended_assertions,
    generate_promptfoo_config,
    parse_provider,
)


def test_generate_assertions_code_fence_contains_triple_backtick() -> None:
    r = generate_assertions("See below:\n```python\nx = 1\n```\nDone.")
    assert {"type": "contains", "value": "```"} in r


def test_generate_assertions_extracts_snake_case_identifiers() -> None:
    r = generate_assertions(
        "Store the refresh_token and validate the oauth_client identifier."
    )
    values = [a["value"] for a in r if a["type"] == "contains"]
    assert "refresh_token" in values
    assert "oauth_client" in values


def test_generate_assertions_ignores_short_tokens() -> None:
    r = generate_assertions("Use x_y and ab only.")  # ab too short; x_y length 3
    assert not any(a.get("value") == "x_y" for a in r)


def test_generate_assertions_ignores_common_words() -> None:
    r = generate_assertions(
        "this that function should return something useful for the user"
    )
    for a in r:
        if a["type"] == "contains":
            assert a["value"] not in ("this", "that", "function", "return")


def test_generate_assertions_limits_identifier_count() -> None:
    text = " ".join(
        f"use_{name}_here"
        for name in ("alpha", "bravo", "charlie", "delta", "echo")
    )
    r = generate_assertions(text)
    id_contains = [a for a in r if a["type"] == "contains" and a["value"] != "```"]
    assert len(id_contains) <= 3


def test_generate_assertions_long_response_adds_length_javascript() -> None:
    text = "word " * 120  # > 500 chars
    r = generate_assertions(text)
    js = [a for a in r if a["type"] == "javascript"]
    assert len(js) == 1
    assert js[0]["value"] == "output.length > 200"


def test_generate_assertions_short_response_no_length_assertion() -> None:
    r = generate_assertions("Short reply about refresh_token only.")
    assert not any(a["type"] == "javascript" for a in r)


def test_generate_assertions_empty_or_whitespace() -> None:
    assert generate_assertions("") == []
    assert generate_assertions("   \n\t  ") == []
    assert generate_assertions(None) == []  # type: ignore[arg-type]


def test_generate_assertions_combined_code_identifiers_and_length() -> None:
    filler = "detail " * 80  # push length > 500
    resp = (
        "Example:\n```\ncode\n```\n"
        "Discuss refresh_token, oauth_client, and session_store.\n"
        f"{filler}"
    )
    r = generate_assertions(resp)
    types_values = [(a["type"], a["value"]) for a in r]
    assert ("contains", "```") in types_values
    assert ("contains", "refresh_token") in types_values
    assert ("contains", "oauth_client") in types_values
    assert any(t == "javascript" and "output.length" in v for t, v in types_values)
    assert len(r) <= 4


def test_generate_promptfoo_config_yaml_has_assertion_note() -> None:
    pairs = [
        {
            "prompt": "p",
            "response": "```\nx\n```",
            "timestamp": "t",
            "trace_hash": "h",
        }
    ]
    y = generate_promptfoo_config(pairs, [parse_provider("x=http://127.0.0.1:1/v1")])
    assert y.startswith("# NOTE: Assertions are heuristic")
    doc = yaml.safe_load(y)
    assert "assert" in doc["tests"][0]
    assert doc["tests"][0]["assert"][0]["type"] == "contains"


def test_generate_promptfoo_config_omits_assert_when_none() -> None:
    pairs = [
        {
            "prompt": "hi",
            "response": "ok",
            "timestamp": "t",
            "trace_hash": "h",
        }
    ]
    y = generate_promptfoo_config(pairs, [parse_provider("x=http://127.0.0.1:1/v1")])
    doc = yaml.safe_load(y)
    assert "assert" not in doc["tests"][0]


def test_build_ollama_provider_native_format_default() -> None:
    p = build_ollama_provider("qwen3-coder:30b")
    assert p == "ollama:chat:qwen3-coder:30b"


def test_build_ollama_provider_with_base_url() -> None:
    p = build_ollama_provider("qwen3-coder:30b", base_url="http://127.0.0.1:11434")
    assert p == {
        "id": "ollama:chat:qwen3-coder:30b",
        "config": {"apiBaseUrl": "http://127.0.0.1:11434"},
    }


def test_parse_provider_typed_ollama_preserves_exact_model_name() -> None:
    p = parse_provider("ollama:qwen3-coder:30b")
    assert p == "ollama:chat:qwen3-coder:30b"


def test_parse_provider_typed_ollama_with_inline_base_url() -> None:
    p = parse_provider("ollama:qwen3-coder:30b=http://127.0.0.1:11434")
    assert p == {
        "id": "ollama:chat:qwen3-coder:30b",
        "config": {"apiBaseUrl": "http://127.0.0.1:11434"},
    }


def test_parse_provider_typed_openai_model() -> None:
    p = parse_provider("openai:gpt-5.4")
    assert p == {"id": "openai:chat:gpt-5.4"}


def test_build_judge_provider_returns_string_provider_id() -> None:
    """build_judge_provider returns the documented grader-override
    shape — a plain provider id string — not a nested dict with an
    apiKey placeholder.  This is what the Promptfoo docs show for
    `provider:` on an llm-rubric assertion."""
    p = build_judge_provider(
        provider="openai",
        model="gpt-5.4",
        api_key_env_var="OPENAI_API_KEY",
    )
    assert p == "openai:chat:gpt-5.4"


def test_build_judge_provider_does_not_embed_apikey_placeholder() -> None:
    """The api_key_env_var argument must NOT be interpolated into the
    return value — Promptfoo resolves the env var at runtime.
    Baking ``${OPENAI_API_KEY}`` into the YAML was the documented
    failure mode in the user-reported bug."""
    p = build_judge_provider(
        provider="openai",
        model="gpt-5.4",
        api_key_env_var="OPENAI_API_KEY",
    )
    assert isinstance(p, str)
    assert "OPENAI_API_KEY" not in p
    assert "apiKey" not in p
    assert "${" not in p


def test_generate_open_ended_assertions_contains_llm_rubric() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    assertions = generate_open_ended_assertions(judge)
    assert assertions[0] == {"type": "javascript", "value": "output.trim().length >= 200"}
    assert assertions[1]["type"] == "llm-rubric"
    # Documented grader-override shape is a plain provider string.
    assert assertions[1]["provider"] == "openai:chat:gpt-5.4"
    rubric = assertions[1]["value"]
    assert "Overall, judge based on usefulness and correctness, not perfection." in rubric
    assert "Score high only when" not in rubric


def test_generate_promptfoo_config_judge_mode_uses_llm_rubric_assertions() -> None:
    pairs = [
        {
            "prompt": "Refactor the cache layer to reduce stale reads.",
            "response": "old response anchor",
            "timestamp": "t",
            "trace_hash": "h",
        }
    ]
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        pairs,
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
    )
    assert y.startswith("# NOTE: Assertions use llm-rubric")
    doc = yaml.safe_load(y)
    assert doc["providers"] == ["ollama:chat:qwen3-coder:30b"]
    assert doc["tests"][0]["assert"][0] == {
        "type": "javascript",
        "value": "output.trim().length >= 200",
    }
    assert doc["tests"][0]["assert"][1]["type"] == "llm-rubric"
    # llm-rubric grader override must be a plain provider id string,
    # NOT a nested dict with an ${OPENAI_API_KEY} placeholder.
    assert doc["tests"][0]["assert"][1]["provider"] == "openai:chat:gpt-5.4"
    # The exported YAML must not bake the env-var placeholder in at all.
    assert "${OPENAI_API_KEY}" not in y
    assert "apiKey" not in y


def test_single_shot_prefix_applied_to_prompt_template() -> None:
    """The prompt template wraps {{prompt}} with the single-shot instruction prefix."""
    pairs = [
        {
            "prompt": "Fix the flaky test in auth.py",
            "response": "here is the fix",
            "timestamp": "t",
            "trace_hash": "h",
        }
    ]
    y = generate_promptfoo_config(pairs, [parse_provider("x=http://127.0.0.1:1/v1")])
    doc = yaml.safe_load(y)
    template = doc["prompts"][0]
    assert template.startswith(SINGLE_SHOT_PREFIX)
    assert template.endswith("{{prompt}}")
    assert "Do not ask for clarification" in template
    assert "Do not describe what you will do" in template
    assert "Produce the final result directly" in template


def test_single_shot_prefix_preserves_original_prompt_in_vars() -> None:
    """The original prompt text is stored unmodified in test vars."""
    original = "Refactor the cache layer to reduce stale reads."
    pairs = [
        {
            "prompt": original,
            "response": "old response",
            "timestamp": "t",
            "trace_hash": "h",
        }
    ]
    y = generate_promptfoo_config(pairs, [parse_provider("x=http://127.0.0.1:1/v1")])
    doc = yaml.safe_load(y)
    assert doc["tests"][0]["vars"]["prompt"] == original


def test_single_shot_prefix_applied_with_judge_mode() -> None:
    """Single-shot prefix is present in both judge and heuristic modes."""
    pairs = [
        {
            "prompt": "Add retry logic to the HTTP client.",
            "response": "old response",
            "timestamp": "t",
            "trace_hash": "h",
        }
    ]
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        pairs,
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
    )
    doc = yaml.safe_load(y)
    template = doc["prompts"][0]
    assert template.startswith(SINGLE_SHOT_PREFIX)
    assert template.endswith("{{prompt}}")


def test_ollama_provider_with_judge_and_prefix_no_sk_local() -> None:
    """Regression: Ollama evaluated provider + OpenAI judge + prompt prefix must not
    emit sk-local or openai:chat for the evaluated model."""
    pairs = [
        {
            "prompt": "Fix the flaky test in auth.py and add coverage.",
            "response": "old response text",
            "timestamp": "2026-04-05T00:03:28Z",
            "trace_hash": "abc123",
        }
    ]
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        pairs,
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
    )
    doc = yaml.safe_load(y)

    assert doc["providers"] == ["ollama:chat:qwen3-coder:30b"]
    assert "sk-local" not in y

    template = doc["prompts"][0]
    assert template.startswith(SINGLE_SHOT_PREFIX)
    assert template.endswith("{{prompt}}")

    judge_in_yaml = doc["tests"][0]["assert"][1]["provider"]
    # Plain-string grader override (no nested dict, no embedded apiKey).
    assert judge_in_yaml == "openai:chat:gpt-5.4"
    assert "${OPENAI_API_KEY}" not in y
    assert "apiKey" not in y

    assert doc["tests"][0]["vars"]["prompt"] == pairs[0]["prompt"]


def test_generated_yaml_does_not_contain_old_strict_rubric() -> None:
    pairs = [
        {"prompt": "Fix the bug.", "response": "Done.", "timestamp": "t", "trace_hash": "h"}
    ]
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(pairs, ["ollama:chat:qwen3-coder:30b"], judge_provider=judge)
    assert "Score high only when" not in y


def test_generated_yaml_contains_new_holistic_rubric() -> None:
    pairs = [
        {"prompt": "Fix the bug.", "response": "Done.", "timestamp": "t", "trace_hash": "h"}
    ]
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(pairs, ["ollama:chat:qwen3-coder:30b"], judge_provider=judge)
    assert "Overall, judge based on usefulness and correctness, not perfection." in y


def test_generate_promptfoo_config_without_judge_keeps_heuristic_assertions() -> None:
    pairs = [
        {
            "prompt": "p",
            "response": "```\nprint('x')\n```",
            "timestamp": "t",
            "trace_hash": "h",
        }
    ]
    y = generate_promptfoo_config(
        pairs,
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=None,
    )
    doc = yaml.safe_load(y)
    assert doc["tests"][0]["assert"][0] == {"type": "contains", "value": "```"}


# ---- Diff-aware judging tests ----


def test_select_rubric_standalone_by_default() -> None:
    assert _select_rubric() == _STANDALONE_RUBRIC


def test_select_rubric_diff_aware() -> None:
    assert _select_rubric(diff_aware=True) == _DIFF_AWARE_RUBRIC


def test_select_rubric_patch_mode_overrides_diff_aware() -> None:
    assert _select_rubric(diff_aware=True, patch_mode=True) == _PATCH_MODE_RUBRIC
    assert _select_rubric(patch_mode=True) == _PATCH_MODE_RUBRIC


def test_diff_aware_rubric_evaluates_as_modification() -> None:
    assert "modification" in _DIFF_AWARE_RUBRIC
    assert "original" in _DIFF_AWARE_RUBRIC.lower()
    assert "not on formatting or completeness" in _DIFF_AWARE_RUBRIC


def test_patch_mode_rubric_mentions_unified_diff() -> None:
    assert "unified diff" in _PATCH_MODE_RUBRIC
    assert "patch" in _PATCH_MODE_RUBRIC.lower()


def test_generate_open_ended_assertions_diff_aware_rubric() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    assertions = generate_open_ended_assertions(judge, diff_aware=True)
    rubric = assertions[1]["value"]
    assert rubric == _DIFF_AWARE_RUBRIC
    assert "modification" in rubric


def test_generate_open_ended_assertions_patch_mode_rubric() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    assertions = generate_open_ended_assertions(judge, patch_mode=True)
    rubric = assertions[1]["value"]
    assert rubric == _PATCH_MODE_RUBRIC
    assert "unified diff" in rubric


def _make_pair_with_context() -> dict:
    return {
        "prompt": "Fix the bug in utils.py",
        "response": "old response",
        "timestamp": "t",
        "trace_hash": "h",
        "file_context": [{"path": "utils.py", "content": "def foo(): pass"}],
    }


def _make_pair_without_context() -> dict:
    return {
        "prompt": "Fix the bug in utils.py",
        "response": "old response",
        "timestamp": "t",
        "trace_hash": "h",
    }


def test_config_diff_aware_uses_diff_rubric_when_context_present() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        [_make_pair_with_context()],
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
        diff_aware=True,
    )
    assert "modification" in y
    assert "not on formatting or completeness" in y


def test_config_diff_aware_falls_back_to_standalone_without_context() -> None:
    """Pairs without file_context should get the standalone rubric even
    when diff_aware=True globally."""
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        [_make_pair_without_context()],
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
        diff_aware=True,
    )
    assert "usefulness and correctness, not perfection" in y
    assert "modification" not in y


def test_config_patch_mode_adds_diff_output_instruction() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        [_make_pair_with_context()],
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
        patch_mode=True,
    )
    doc = yaml.safe_load(y)
    template = doc["prompts"][0]
    assert DIFF_OUTPUT_INSTRUCTION in template
    assert "unified diff" in template


def test_config_patch_mode_uses_patch_rubric_for_context_pairs() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        [_make_pair_with_context()],
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
        patch_mode=True,
    )
    doc = yaml.safe_load(y)
    rubric = doc["tests"][0]["assert"][1]["value"]
    assert "unified diff" in rubric
    assert "patch" in rubric.lower()


def test_config_no_patch_instruction_without_flag() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        [_make_pair_with_context()],
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
        diff_aware=True,
    )
    doc = yaml.safe_load(y)
    template = doc["prompts"][0]
    assert DIFF_OUTPUT_INSTRUCTION not in template


def test_config_mixed_pairs_get_appropriate_rubrics() -> None:
    """A pair with context gets diff-aware rubric; a pair without gets standalone."""
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        [_make_pair_with_context(), _make_pair_without_context()],
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
        diff_aware=True,
    )
    doc = yaml.safe_load(y)
    rubric_0 = doc["tests"][0]["assert"][1]["value"]
    rubric_1 = doc["tests"][1]["assert"][1]["value"]
    assert rubric_0 == _DIFF_AWARE_RUBRIC
    assert rubric_1 == _STANDALONE_RUBRIC


def test_config_prompt_includes_file_markers_when_context_present() -> None:
    y = generate_promptfoo_config(
        [_make_pair_with_context()],
        ["ollama:chat:qwen3-coder:30b"],
    )
    doc = yaml.safe_load(y)
    prompt = doc["tests"][0]["vars"]["prompt"]
    assert "--- utils.py ---" in prompt
    assert "def foo(): pass" in prompt


def test_backward_compat_no_diff_aware_no_patch_uses_standalone() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    y = generate_promptfoo_config(
        [_make_pair_with_context()],
        ["ollama:chat:qwen3-coder:30b"],
        judge_provider=judge,
    )
    assert "usefulness and correctness, not perfection" in y
    assert "modification" not in y
