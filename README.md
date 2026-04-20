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

The generated YAML uses the plain-string form Promptfoo documents (`provider: openai:chat:gpt-5.4`). No secrets are written into the generated YAML — the judge reads `OPENAI_API_KEY` from the environment at runtime.

For `FIX_BUG` and localized `MODIFY_CODE` turns, tap synthesizes a **code-specific rubric** that quotes the buggy code, spells out `VALID / may remain`, `INVALID / must change`, `PASS if`, `Do NOT require`, and `Reject ONLY if` sections, and names the target function concretely. This makes LLM-as-a-judge scoring robust for small repairs without hand-authoring rubrics.

### LLM rubric refinement (default)

The deterministic rubric is then **refined by an LLM** so the `PASS` / `FAIL` conditions are written in task-aware prose rather than templated boilerplate — the distinction between a valid guard `return` and an invalid unconditional `return`, for example, tends to score far more reliably when the judge sees it spelled out concretely. Refinement is **on by default** and reads `OPENAI_API_KEY` from either the environment or a local `.env` file:

```bash
# .env in your project root
OPENAI_API_KEY=sk-...
```

| Flag | Default | Behavior |
|---|---|---|
| `--llm-refine-rubrics` / `--no-llm-refine-rubrics` | on | Rewrite each deterministic rubric with an OpenAI model (default model: `gpt-5.4`). Disable with `--no-llm-refine-rubrics` for fully deterministic output. |
| `--llm-refine-model MODEL` | `gpt-5.4` | Override the refinement model. |

Refined rubrics are cached on disk under `.morph/rubric_cache/` (or `~/.cache/tap/rubric_cache/` when no Morph repo is present) keyed by `(prompt, code_context, draft_rubric, model)` so re-running `tap extract` on the same traces does not incur repeated API calls. When refinement is unavailable (missing API key, network error), tap silently falls back to the deterministic rubric and records `metadata.rubric_refined: false` so the audit trail remains honest.

**No API key is ever embedded in the generated YAML** — the refinement call happens at `tap extract` time only; Promptfoo reads the judge key from the environment at `promptfoo eval` time.

## Repair output mode

For `FIX_BUG` and `MODIFY_CODE` turns under `--replay-mode agentic --replay-target text_only`, tap chooses the output shape that is easiest to grade:

| Flag | Default | Behavior |
|---|---|---|
| `--fix-bug-output-mode` | `auto` | `auto` picks `function_only` for single-function repairs, `unified_diff` otherwise. Pass `function_only` or `unified_diff` to force a shape. |
| `--modify-code-output-mode` | `auto` | Same choices; applies to `MODIFY_CODE` turns. |

`function_only` turns ask the model to return the complete corrected function source (no diff, no full file, no prose) and grade it with a code-specific rubric that names the target function. `unified_diff` turns ask for a localized patch and grade semantic equivalence of the change.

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

Tests live in the `tests/` directory and cover every stage of the pipeline: trace
parsing, agentic context selection, rubric generation, YAML wiring, and end-to-end
CLI behavior.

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

## Contributing

Contributions are welcome. Before opening a PR:

1. `uv sync` to install dependencies.
2. Make your change with accompanying tests under `tests/`.
3. `uv run pytest` locally — the suite is fast (< 2s) and all tests must pass.
4. Keep changes minimal and well-scoped; prefer extending an existing module over
   adding a new one unless the boundary is clearly justified.

## License

[MIT](LICENSE).
