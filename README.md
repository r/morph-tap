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
  --provider qwen3.5=http://127.0.0.1:8080/v1 \
  --provider gemma4=http://127.0.0.1:8081/v1 \
  --output eval.yaml

promptfoo eval
```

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
