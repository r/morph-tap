"""Promptfoo YAML generation."""

from __future__ import annotations

import re
from typing import Any

import yaml

from tap.file_context import format_prompt_with_context

# Common English / boilerplate tokens to avoid as "identifier" anchors.
_COMMON_IDENTIFIER_SKIP: frozenset[str] = frozenset(
    {
        "that",
        "this",
        "these",
        "those",
        "with",
        "from",
        "have",
        "been",
        "were",
        "will",
        "would",
        "could",
        "should",
        "what",
        "when",
        "where",
        "which",
        "while",
        "your",
        "they",
        "them",
        "their",
        "there",
        "here",
        "then",
        "than",
        "into",
        "over",
        "also",
        "only",
        "just",
        "like",
        "some",
        "such",
        "very",
        "make",
        "does",
        "done",
        "each",
        "both",
        "many",
        "most",
        "other",
        "another",
        "between",
        "through",
        "during",
        "before",
        "after",
        "above",
        "below",
        "under",
        "again",
        "once",
        "function",
        "return",
        "class",
        "import",
        "export",
        "public",
        "static",
        "final",
        "void",
        "true",
        "false",
        "null",
        "undefined",
        "string",
        "number",
        "object",
        "array",
        "const",
        "let",
        "var",
        "self",
        "python",
        "javascript",
        "typescript",
    }
)

_MAX_ASSERTIONS = 4
_MIN_IDENTIFIER_LEN = 4
_MAX_IDENTIFIER_ASSERTIONS = 3
_LENGTH_THRESHOLD_ORIGINAL = 500
_LENGTH_ASSERTION_MIN_OUTPUT = 200
_OPEN_ENDED_MIN_OUTPUT = 200
_DEFAULT_JUDGE_MODEL = "gpt-5.4"
_DEFAULT_JUDGE_API_KEY_ENV_VAR = "OPENAI_API_KEY"

SINGLE_SHOT_PREFIX = (
    "You must provide a complete, self-contained answer to the task below. "
    "Do not ask for clarification. Do not describe what you will do. "
    "Produce the final result directly.\n\n"
)

_SNAKE = re.compile(r"\b[a-z][a-z0-9]*(?:_[a-z0-9]+)+\b")
_CAMEL = re.compile(r"\b[a-z][a-z0-9]*(?:[A-Z][a-zA-Z0-9]*)+\b")
_PASCAL = re.compile(r"\b[A-Z][a-z]+(?:[A-Z][a-zA-Z0-9]*)+\b")


class _PromptfooDumper(yaml.SafeDumper):
    """YAML dumper that uses literal block style for multiline strings."""


def _represent_str_for_promptfoo(dumper: yaml.SafeDumper, data: str) -> Any:
    if "\n" in data:
        return dumper.represent_scalar("tag:yaml.org,2002:str", data, style="|")
    return dumper.represent_scalar("tag:yaml.org,2002:str", data)


_PromptfooDumper.add_representer(str, _represent_str_for_promptfoo)


def _collect_identifiers(text: str, max_count: int) -> list[str]:
    """Return distinct identifier-like tokens in first-occurrence order (weak heuristic)."""
    spans: list[tuple[int, int, str]] = []
    for pat in (_SNAKE, _CAMEL, _PASCAL):
        for m in pat.finditer(text):
            spans.append((m.start(), m.end(), m.group(0)))
    spans.sort(key=lambda s: (s[0], -(s[1] - s[0])))

    out: list[str] = []
    seen_lower: set[str] = set()
    last_end = -1
    for start, end, word in spans:
        if start < last_end:
            continue
        if len(word) < _MIN_IDENTIFIER_LEN:
            continue
        lw = word.lower()
        if lw in _COMMON_IDENTIFIER_SKIP:
            continue
        if lw in seen_lower:
            continue
        seen_lower.add(lw)
        out.append(word)
        last_end = end
        if len(out) >= max_count:
            break
    return out


def generate_assertions(response_text: str) -> list[dict[str, str]]:
    """Build weak promptfoo assertions from an original assistant response (heuristic)."""
    if not isinstance(response_text, str):
        return []
    text = response_text.strip()
    if not text:
        return []

    assertions: list[dict[str, str]] = []
    has_fence = "```" in text
    wants_length = len(text) > _LENGTH_THRESHOLD_ORIGINAL

    reserved = (1 if has_fence else 0) + (1 if wants_length else 0)
    id_slots = min(_MAX_IDENTIFIER_ASSERTIONS, max(0, _MAX_ASSERTIONS - reserved))
    identifiers = _collect_identifiers(text, id_slots)

    if has_fence:
        assertions.append({"type": "contains", "value": "```"})
    for ident in identifiers:
        assertions.append({"type": "contains", "value": ident})
    if wants_length:
        assertions.append(
            {
                "type": "javascript",
                "value": f"output.length > {_LENGTH_ASSERTION_MIN_OUTPUT}",
            }
        )

    return assertions[:_MAX_ASSERTIONS]


def parse_provider(
    value: str,
    *,
    ollama_base_url: str | None = None,
) -> dict[str, Any] | str:
    """Parse a generation provider spec into a promptfoo provider entry.

    Supported forms:
    - ``ollama:MODEL`` (preferred for local Ollama)
    - ``ollama:MODEL=BASE_URL`` (optional Ollama URL override)
    - ``openai:MODEL`` (OpenAI-hosted model)
    - ``openai:MODEL=BASE_URL`` (OpenAI-compatible endpoint)
    - ``NAME=BASE_URL`` (legacy OpenAI-compatible local endpoint)
    """
    raw = value.strip()
    if not raw:
        raise ValueError("Invalid provider: value is empty.")

    provider_type, sep, remainder = raw.partition(":")
    if sep and provider_type.strip().lower() in {"ollama", "openai"}:
        normalized_type = provider_type.strip().lower()
        model_part, has_inline_base_url, inline_base_url = remainder.partition("=")
        model = model_part.strip()
        if not model:
            raise ValueError(
                f"Invalid provider {value!r}: missing model after '{normalized_type}:'."
            )
        base_url = inline_base_url.strip() if has_inline_base_url else None
        if has_inline_base_url and not base_url:
            raise ValueError(
                f"Invalid provider {value!r}: base URL after '=' is empty."
            )
        if normalized_type == "ollama":
            return build_ollama_provider(
                model,
                base_url=base_url if has_inline_base_url else ollama_base_url,
            )
        provider: dict[str, Any] = {"id": f"openai:chat:{model}"}
        if has_inline_base_url:
            provider["config"] = {"baseURL": base_url}
        return provider

    # Backward-compatible legacy mode: NAME=BASE_URL
    if "=" not in raw:
        raise ValueError(
            f"Invalid provider {value!r}: expected one of "
            "'ollama:MODEL', 'openai:MODEL', or legacy 'NAME=BASE_URL'."
        )
    name, _, rest = raw.partition("=")
    name = name.strip()
    url = rest.strip()
    if not name:
        raise ValueError(
            f"Invalid provider {value!r}: provider name before '=' is empty."
        )
    if not url:
        raise ValueError(
            f"Invalid provider {value!r}: base URL after '=' is empty."
        )
    if not url.startswith(("http://", "https://")):
        hint = ""
        if url.lower() in {"ollama", "ollama:"}:
            hint = f" Did you mean 'ollama:{name}'?"
        raise ValueError(
            f"Invalid provider {value!r}: base URL {url!r} does not look like "
            f"an HTTP(S) URL.{hint} Use 'ollama:MODEL' for local Ollama or "
            f"'NAME=http://...' for OpenAI-compatible endpoints."
        )
    return {
        "id": f"openai:chat:{name}",
        "config": {
            "baseURL": url,
            "apiKey": "sk-local",
        },
    }


def build_ollama_provider(
    model: str,
    *,
    base_url: str | None = None,
) -> dict[str, Any] | str:
    """Build a promptfoo Ollama provider entry."""
    raw_model = model.strip()
    if not raw_model:
        raise ValueError("Invalid Ollama model: model name is empty.")
    provider_id = f"ollama:chat:{raw_model}"
    if base_url is None:
        return provider_id
    raw_base_url = base_url.strip()
    if not raw_base_url:
        raise ValueError("Invalid Ollama base URL: value is empty.")
    return {"id": provider_id, "config": {"apiBaseUrl": raw_base_url}}


def build_judge_provider(
    *,
    provider: str,
    model: str = _DEFAULT_JUDGE_MODEL,
    api_key_env_var: str = _DEFAULT_JUDGE_API_KEY_ENV_VAR,
) -> dict[str, Any]:
    """Build a provider definition for llm-rubric judge assertions."""
    normalized = provider.strip().lower()
    if normalized != "openai":
        raise ValueError(
            f"Unsupported judge provider {provider!r}; currently only 'openai' is supported."
        )
    judge_model = model.strip()
    if not judge_model:
        raise ValueError("Invalid judge model: value is empty.")
    env_var = api_key_env_var.strip()
    if not env_var:
        raise ValueError("Invalid judge API key env var: value is empty.")
    return {
        "id": f"openai:chat:{judge_model}",
        "config": {"apiKey": f"${{{env_var}}}"},
    }


def generate_open_ended_assertions(judge_provider: dict[str, Any]) -> list[dict[str, Any]]:
    """Generate robust assertions for open-ended coding-task prompts."""
    rubric = (
        "Evaluate whether the assistant response is a strong, actionable answer to the "
        "coding task in the prompt.\n\n"
        "Score high only when the response:\n"
        "- Directly addresses the requested change.\n"
        "- Is technically plausible and internally consistent.\n"
        "- Is specific and actionable (clear steps, code-level guidance, or concrete edits).\n"
        "- Includes implementation detail when appropriate for bug fixes, refactors, CLI "
        "improvements, tests, or configuration changes.\n"
        "- Respects constraints stated in the prompt.\n"
        "- Avoids unnecessary requests for clarification when enough context is provided.\n\n"
        "Score low when the response:\n"
        "- Is generic or vague.\n"
        "- Fails to address the actual task.\n"
        "- Asks for missing context unnecessarily.\n"
        "- Provides implausible, off-target, or non-actionable guidance."
    )
    return [
        {
            "type": "javascript",
            "value": f"output.trim().length >= {_OPEN_ENDED_MIN_OUTPUT}",
        },
        {
            "type": "llm-rubric",
            "provider": judge_provider,
            "value": rubric,
        },
    ]


def generate_promptfoo_config(
    pairs: list[dict],
    providers: list[dict[str, Any] | str],
    *,
    judge_provider: dict[str, Any] | None = None,
) -> str:
    """Build a promptfoo YAML document with configurable assertion strategy."""
    tests: list[dict[str, Any]] = []
    for pair in pairs:
        prompt_text = pair["prompt"]
        file_ctx = pair.get("file_context")
        if file_ctx:
            prompt_text = format_prompt_with_context(prompt_text, file_ctx)
        entry: dict[str, Any] = {
            "vars": {"prompt": prompt_text},
            "metadata": {
                "source_trace": pair["trace_hash"],
                "original_timestamp": pair["timestamp"],
            },
        }
        raw_response = pair.get("response", "")
        if judge_provider is not None:
            asserts = generate_open_ended_assertions(judge_provider)
        else:
            asserts = (
                generate_assertions(raw_response) if isinstance(raw_response, str) else []
            )
        if asserts:
            entry["assert"] = asserts
        tests.append(entry)

    prompt_template = SINGLE_SHOT_PREFIX + "{{prompt}}"

    doc: dict[str, Any] = {
        "description": "Morph trace evaluation",
        "providers": providers,
        "prompts": [prompt_template],
        "tests": tests,
    }

    text = yaml.dump(
        doc,
        Dumper=_PromptfooDumper,
        default_flow_style=False,
        sort_keys=False,
        allow_unicode=True,
        width=4096,
    )
    if judge_provider is not None:
        header = (
            "# NOTE: Assertions use llm-rubric for open-ended coding prompts.\n"
            "# Judge provider credentials are read from environment variables only.\n"
        )
    else:
        header = (
            "# NOTE: Assertions are heuristic and derived from original responses.\n"
            "# They are intended to catch obvious failures, not enforce exact correctness.\n"
        )
    return header + text.rstrip() + "\n"
