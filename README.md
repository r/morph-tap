# tap

**tap** turns real Morph traces into [promptfoo](https://www.promptfoo.dev/) evaluation suites. You benchmark models on prompts that actually appeared in your workflow—not hand-picked toy examples—so model choice reflects how you really work.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or another Python environment manager
- [morph](https://github.com/morph-vcs/morph) CLI installed and on your `PATH`
- [promptfoo](https://www.promptfoo.dev/docs/installation/) installed

## Installation

From the repository root:

```bash
uv sync
```

This creates `.venv`, installs **tap** in editable mode, and pulls dev dependencies (e.g. pytest). Use `uv run tap …` or activate `.venv` and run `tap` on your `PATH`.

To install without dev dependencies:

```bash
uv sync --no-dev
```

## Quick start

```bash
tap summary --since 7d

tap extract \
  --since 7d \
  --max-prompts 50 \
  --provider ollama:qwen3-coder:30b \
  --provider ollama:deepseek-coder:33b \
  --output eval.yaml

promptfoo eval
```

To use OpenAI-compatible local endpoints instead of Ollama-native providers, keep using:

```bash
tap extract \
  --provider qwen3.5=http://127.0.0.1:8080/v1 \
  --output eval.yaml
```

Provider formats:

- `ollama:<model>` (recommended for local Ollama, preserves exact model names)
- `ollama:<model>=<base_url>` (optional Ollama URL override)
- `openai:<model>` (OpenAI-hosted model)
- `openai:<model>=<base_url>` (OpenAI-compatible endpoint override)
- `name=<base_url>` (legacy OpenAI-compatible local endpoint syntax)

To enable LLM-as-judge assertions for open-ended coding prompts:

```bash
export OPENAI_API_KEY=...

tap extract \
  --provider ollama:qwen3-coder:30b \
  --judge-provider openai \
  --judge-model gpt-5.4 \
  --output eval.yaml
```

`--judge-provider openai` switches assertions to a length check + `llm-rubric` and reads credentials from environment variables only (default: `OPENAI_API_KEY`). No secrets are written into generated YAML.

If you need to read a different Morph workspace than your current directory, use:

```bash
tap --workspace /path/to/project summary --since 7d
```

## Example output

Generated YAML looks like:

```yaml
description: "Morph trace evaluation"

tests:
  - vars:
      prompt: "Fix the failing test in auth.py"
```

(Your file will include providers, assertions, and full test entries.)

## Concept

Morph records the prompts from real sessions. **tap** extracts and normalizes them into a promptfoo dataset. **promptfoo** runs those prompts against the models you configure. Together, that closes a loop: measure models on production-like traffic, compare results, and refine which models you use day to day.
