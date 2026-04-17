# tap

**tap** extracts real prompts from [Morph](https://github.com/morph-labs/morph) traces and generates [promptfoo](https://www.promptfoo.dev/) evaluation suites. Instead of hand-writing test cases, you benchmark models on prompts that actually appeared in your workflow.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or another Python environment manager
- [morph](https://github.com/morph-labs/morph) CLI installed and on your `PATH`
- [promptfoo](https://www.promptfoo.dev/docs/installation/) installed (for running evaluations)

## Installation

```bash
uv sync
```

This creates `.venv`, installs tap in editable mode, and pulls dev dependencies. Use `uv run tap …` or activate `.venv` and call `tap` directly.

## Usage

### See what's available

```bash
tap summary --since 7d
```

### Generate a promptfoo evaluation

```bash
tap extract \
  --since 7d \
  --max-prompts 50 \
  --provider ollama:qwen3-coder:30b \
  --output eval.yaml

promptfoo eval
```

### Preview prompts without writing YAML

```bash
tap extract --since 7d --preview
```

### Point at a different workspace

```bash
tap --workspace /path/to/project summary --since 7d
```

## Provider formats

| Format | Example |
|---|---|
| `ollama:<model>` | `ollama:qwen3-coder:30b` |
| `ollama:<model>=<url>` | `ollama:qwen3-coder:30b=http://host:11434` |
| `openai:<model>` | `openai:gpt-5.4` |
| `openai:<model>=<url>` | `openai:gpt-5.4=https://my-proxy/v1` |
| `name=<url>` (legacy) | `mymodel=http://127.0.0.1:8080/v1` |

## LLM-as-judge assertions

For open-ended coding prompts, tap can generate `llm-rubric` assertions scored by a judge model:

```bash
export OPENAI_API_KEY=...

tap extract \
  --provider ollama:qwen3-coder:30b \
  --judge-provider openai \
  --judge-model gpt-5.4 \
  --output eval.yaml
```

No secrets are written into the generated YAML — the judge reads credentials from the environment variable.

## Replay modes

| Mode | Flag | Behavior |
|---|---|---|
| Oneshot (default) | `--replay-mode oneshot` | Extracts the user prompt only |
| Agentic | `--replay-mode agentic` | Includes file reads, tool outputs, prior assistant reasoning, and errors from the session |

## File context enrichment

`--include-file-context` attaches workspace file contents referenced in traces to each prompt. `--require-diff-output` implies `--include-file-context` and instructs models to produce unified diffs.

## Architecture

tap has a thin adapter layer (`tap/morph_adapter.py`) that owns all Morph CLI interaction. The rest of tap operates on normalized data structures and never touches Morph internals directly.

**Morph** owns recording, storage, and object retrieval. **tap** owns run selection, filtering, deduplication, sampling, assertion generation, and promptfoo YAML output.

See `TAP_MORPH_ALIGNMENT.md` for the full architectural boundary.

## Development

```bash
uv sync
uv run pytest
```

Tests live in the `tests/` directory.

## Pipeline

```
morph run list → morph run show → morph show <trace>
       ↓                ↓                ↓
   run hashes      trace hash       trace JSON
                                        ↓
                                  turn extraction
                                        ↓
                              filter → dedupe → sample
                                        ↓
                                  promptfoo YAML
```
