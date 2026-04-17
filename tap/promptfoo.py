"""Promptfoo YAML generation."""

from __future__ import annotations

import re
from typing import Any

import yaml

from tap.file_context import format_prompt_with_context
from tap.replay import AGENTIC_PREFIX, format_agentic_prompt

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


_STANDALONE_RUBRIC = (
    "Evaluate whether the response is a useful and reasonable answer to the coding task.\n\n"
    "A strong answer:\n"
    "- Addresses the requested change\n"
    "- Is technically plausible\n"
    "- Uses the provided context appropriately\n"
    "- Provides meaningful implementation detail (code, structure, or steps)\n"
    "- Would help a developer make real progress\n\n"
    "Accept:\n"
    "- Partial implementations\n"
    "- Imperfect but reasonable solutions\n"
    "- Minor inconsistencies or assumptions\n\n"
    "Do NOT require:\n"
    "- Perfect completeness\n"
    "- Exact matching structure\n"
    "- Fully runnable code\n\n"
    "A weak answer:\n"
    "- Is generic or vague\n"
    "- Ignores the task\n"
    "- Is clearly incorrect or irrelevant\n\n"
    "Overall, judge based on usefulness and correctness, not perfection."
)

_DIFF_AWARE_RUBRIC = (
    "The prompt includes original source files. Evaluate the response as a "
    "modification to that existing code, not as a standalone answer.\n\n"
    "A strong modification:\n"
    "- Makes a correct change that addresses the task\n"
    "- Is relevant to the files provided in the prompt\n"
    "- Preserves surrounding structure where appropriate\n"
    "- Would work in a real codebase\n\n"
    "Accept:\n"
    "- Full rewrites that are consistent and correct\n"
    "- Partial edits that focus on the relevant section\n"
    "- Restructuring if justified by the task\n"
    "- Diffs, patches, or inline code — any format that communicates the change\n\n"
    "Do NOT require:\n"
    "- A specific output format (diff vs full file vs snippet)\n"
    "- Perfect preservation of unrelated code\n"
    "- Fully runnable code\n\n"
    "Reject:\n"
    "- Ignoring the original code entirely\n"
    "- Unrelated implementations that don't build on the provided files\n"
    "- Clearly incorrect logic\n\n"
    "Overall, judge based on whether the modification is correct, relevant, "
    "and useful — not on formatting or completeness."
)

_PATCH_MODE_RUBRIC = (
    "The prompt includes original source files and the model was asked to "
    "produce a unified diff. Evaluate the response as a patch.\n\n"
    "A strong patch:\n"
    "- Uses unified diff format (--- / +++ / @@ lines)\n"
    "- Addresses the requested change correctly\n"
    "- Would apply cleanly to the original file(s)\n"
    "- Changes only what is necessary\n\n"
    "Accept:\n"
    "- Minor context-line mismatches\n"
    "- Approximate line numbers\n"
    "- Patches that cover part of the change if the covered part is correct\n\n"
    "Do NOT require:\n"
    "- Perfect line numbers\n"
    "- Complete coverage of every implication of the change\n\n"
    "Reject:\n"
    "- Output that is not a diff at all\n"
    "- Diffs that are clearly wrong or unrelated\n"
    "- Ignoring the original code\n\n"
    "Overall, judge based on whether the patch is correct and applicable, "
    "not on cosmetic formatting."
)

DIFF_OUTPUT_INSTRUCTION = (
    "Output your answer as a unified diff (patch) against the original files. "
    "Use standard unified diff format with --- / +++ / @@ headers. "
    "Do not include the full file — only the changed hunks.\n\n"
)


def _select_rubric(*, diff_aware: bool = False, patch_mode: bool = False) -> str:
    """Return the appropriate rubric text for the evaluation mode."""
    if patch_mode:
        return _PATCH_MODE_RUBRIC
    if diff_aware:
        return _DIFF_AWARE_RUBRIC
    return _STANDALONE_RUBRIC


def generate_open_ended_assertions(
    judge_provider: dict[str, Any],
    *,
    diff_aware: bool = False,
    patch_mode: bool = False,
) -> list[dict[str, Any]]:
    """Generate robust assertions for open-ended coding-task prompts."""
    rubric = _select_rubric(diff_aware=diff_aware, patch_mode=patch_mode)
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
    diff_aware: bool = False,
    patch_mode: bool = False,
    replay_mode: str = "oneshot",
) -> str:
    """Build a promptfoo YAML document with configurable assertion strategy.

    When *diff_aware* is True the judge rubric evaluates outputs as
    modifications to existing code (requires file context in pairs).
    When *patch_mode* is True the prompt instructs the model to produce a
    unified diff and the rubric evaluates patch quality.
    When *replay_mode* is ``"agentic"``, prompts are enriched with session
    context and the template uses the agentic prefix.
    """
    is_agentic = replay_mode == "agentic"

    tests: list[dict[str, Any]] = []
    for pair in pairs:
        prompt_text = pair["prompt"]

        if is_agentic:
            agentic_ctx = pair.get("agentic_context")
            if agentic_ctx:
                prompt_text = format_agentic_prompt(prompt_text, agentic_ctx)
        else:
            file_ctx = pair.get("file_context")
            has_context = bool(file_ctx)
            if has_context:
                prompt_text = format_prompt_with_context(prompt_text, file_ctx)

        has_context = bool(
            pair.get("file_context") or pair.get("agentic_context")
        )

        entry: dict[str, Any] = {
            "vars": {"prompt": prompt_text},
            "metadata": {
                "source_trace": pair["trace_hash"],
                "original_timestamp": pair["timestamp"],
                "replay_mode": replay_mode,
            },
        }
        raw_response = pair.get("response", "")
        if judge_provider is not None:
            per_pair_diff_aware = diff_aware and has_context
            per_pair_patch = patch_mode and has_context
            asserts = generate_open_ended_assertions(
                judge_provider,
                diff_aware=per_pair_diff_aware,
                patch_mode=per_pair_patch,
            )
        else:
            asserts = (
                generate_assertions(raw_response) if isinstance(raw_response, str) else []
            )
        if asserts:
            entry["assert"] = asserts
        tests.append(entry)

    if is_agentic:
        prefix = AGENTIC_PREFIX
    else:
        prefix = SINGLE_SHOT_PREFIX
    if patch_mode:
        prefix += DIFF_OUTPUT_INSTRUCTION
    prompt_template = prefix + "{{prompt}}"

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
    if is_agentic:
        header += "# Replay mode: agentic — prompts include session context.\n"
    return header + text.rstrip() + "\n"
