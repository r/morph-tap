"""Tests for heuristic promptfoo assertions derived from original responses."""

from __future__ import annotations

import yaml

from tap.promptfoo import (
    SINGLE_SHOT_PREFIX,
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


def test_build_judge_provider_openai_uses_env_var_api_key() -> None:
    p = build_judge_provider(
        provider="openai",
        model="gpt-5.4",
        api_key_env_var="OPENAI_API_KEY",
    )
    assert p == {
        "id": "openai:chat:gpt-5.4",
        "config": {"apiKey": "${OPENAI_API_KEY}"},
    }


def test_generate_open_ended_assertions_contains_llm_rubric() -> None:
    judge = build_judge_provider(provider="openai", model="gpt-5.4")
    assertions = generate_open_ended_assertions(judge)
    assert assertions[0] == {"type": "javascript", "value": "output.trim().length >= 200"}
    assert assertions[1]["type"] == "llm-rubric"
    assert assertions[1]["provider"]["id"] == "openai:chat:gpt-5.4"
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
    assert doc["tests"][0]["assert"][1]["provider"]["config"]["apiKey"] == (
        "${OPENAI_API_KEY}"
    )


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
    assert judge_in_yaml["id"] == "openai:chat:gpt-5.4"
    assert judge_in_yaml["config"]["apiKey"] == "${OPENAI_API_KEY}"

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
