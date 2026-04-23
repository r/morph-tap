# tap

**tap** turns [Morph](https://r.github.io/morph) traces into [promptfoo](https://www.promptfoo.dev/) evaluation suites. Instead of hand-writing test cases, you benchmark models on prompts that actually appeared in your workflow — with per-prompt rubrics, target-function anchoring, and code-aware grading that work on **any codebase**, not a fixed example project.

The pipeline is deliberately language-agnostic: rubrics defer to each prompt's own task description, target selection resolves commands to handlers via generic heuristics, and schema-drift warnings anchor on fields the AST extractor actually observed in the real code.

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/getting-started/installation/) (recommended) or another Python environment manager
- [morph](https://r.github.io/morph) CLI installed and on your `PATH`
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

### Two-tier rubric generation

tap synthesizes rubrics at two layers:

1. **Dynamic, per-pair rubrics** (preferred). When the turn resolves to a concrete target function in a specific buggy file, `tap/rubric_builders.py` builds a code-aware rubric that quotes the buggy code, names the target function, and spells out `VALID / may remain`, `INVALID / must change`, `PASS if`, `Do NOT require`, and `Reject ONLY if` sections. For `modify_code` turns on dict-shaped records, `tap/schema_anchor.py` adds schema-drift fail conditions anchored on keys the AST extractor actually observed in the target (so the rubric names real fields, not hardcoded examples).
2. **Generic fallback rubrics.** When no target is resolvable (ambiguous turn, multi-file refactor, missing buggy code), tap emits a fully generic artifact rubric that defers every anchor — target symbol, required behaviour, persistence mechanism — to the prompt's own task description. No symbol or command name is ever hardcoded in the fallback text.

Both layers work identically regardless of the source codebase.

### LLM rubric refinement (default)

The deterministic rubric is then **refined by an LLM** so the `PASS` / `FAIL` conditions are written in task-aware prose rather than templated boilerplate. Refinement is **on by default** and reads `OPENAI_API_KEY` from either the environment or a local `.env` file:

```bash
# .env in your project root
OPENAI_API_KEY=sk-...
```

| Flag | Default | Behavior |
|---|---|---|
| `--llm-refine-rubrics` / `--no-llm-refine-rubrics` | on | Rewrite each deterministic rubric with an OpenAI model (default: `gpt-5.4`). Disable for fully deterministic output. |
| `--llm-refine-model MODEL` | `gpt-5.4` | Override the refinement model. |

Refined rubrics are cached on disk under `.morph/rubric_cache/` (or `~/.cache/tap/rubric_cache/` when no Morph repo is present) keyed by `(prompt, code_context, draft_rubric, model)` so re-running `tap extract` on the same traces does not incur repeated API calls. When refinement is unavailable (missing API key, network error), tap silently falls back to the deterministic rubric and records `metadata.rubric_refined: false` so the audit trail remains honest.

**No API key is ever embedded in the generated YAML** — the refinement call happens at `tap extract` time only; Promptfoo reads the judge key from the environment at `promptfoo eval` time.

## Replay modes and targets

Replay controls how a trace is re-rendered as a prompt for the candidate model.

| Mode | Flag | Behavior |
|---|---|---|
| Oneshot (default) | `--replay-mode oneshot` | Extracts the user prompt only |
| Agentic | `--replay-mode agentic` | Includes file reads, tool outputs, prior assistant reasoning, and errors from the session |

Under `--replay-mode agentic`, `--replay-target` picks the render shape:

| Target | Flag | When to use |
|---|---|---|
| Text-only (default) | `--replay-target text_only` | Plain chat-completion providers. Turns are classified per artifact type (`FIX_BUG`, `MODIFY_CODE`, `CREATE_CODE`, `CODE_PLUS_EXPECTED_OUTPUT`, `DIAGNOSE_ONLY`) and each prompt carries an explicit required output format. |
| Tool-agent | `--replay-target tool_agent` | Legacy full-session render. Reserved for future tool-using evaluators. |

## Artifact types and repair output shape

For `FIX_BUG` and `MODIFY_CODE` turns under text-only replay, tap picks the output contract that is easiest to grade fairly:

| Flag | Default | Behavior |
|---|---|---|
| `--fix-bug-output-mode` | `auto` | `auto` picks `function_only` for tiny single-function repairs, `unified_diff` otherwise. Pass `function_only` or `unified_diff` to force a shape. |
| `--modify-code-output-mode` | `auto` | Same choices; applies to `MODIFY_CODE` turns. |
| `--include-create-code` | off | Include `CREATE_CODE` (whole-file scaffolding) turns. Off by default because text-only CREATE is much harder to judge fairly than diff-shaped repair. |

`function_only` turns ask the model to return the complete corrected function source (no diff, no full file, no prose) and grade it with a rubric that names the target function. `unified_diff` turns ask for a localized patch and grade semantic equivalence of the change.

The decision lives in `tap/artifact_selection.py` and is recorded as a human-readable reason (`single_localized_function`, `multi_file_patch_required`, `no_reliable_function_target`, etc.) in the generated YAML's metadata so a reader can always trace *why* a turn got its shape.

## Target selection

For every replay turn, `tap/target_selection.py` answers: *which symbol in the buggy file is the task actually about?* The target drives the function-only contract, the function-scoped rubric, and the `## Starting code` snippet.

The selector uses language-agnostic heuristics, in priority order:

1. **Direct prompt mention** — the task explicitly names a function defined in the file.
2. **Argparse subparser map** — `subparsers.add_parser("X", ...).set_defaults(func=handler_X)` is parsed into a command → handler table.
3. **Manual dispatch chains** — `if cmd == "X": handler_X()`, `match cmd: case "X": ...`, and dictionary dispatch tables (`DISPATCH = {"X": handler_X, ...}`) are all recognised.
4. **Command-to-handler name patterns** — generic conventions like `do_{cmd}`, `handle_{cmd}`, `{cmd}_handler`, `{cmd}_route` are tried when no explicit dispatcher is visible. A prefix-form fallback (`startswith("{cmd}_")` with single-hit uniqueness) also catches conventional handler suffixes without the selector needing to know the project's domain.
5. **Cross-file handler resolution** — when the buggy file is only a dispatcher (e.g. `__main__.py`) that routes to a handler defined in a sibling module, the selector follows the dispatch arrow into the other file using the agentic context's file reads as secondary sources.
6. **Single top-level function** — if the buggy file defines exactly one top-level function and it is unambiguous, it wins.

Every selector result carries a confidence level (`high` / `medium` / `low`) and a reason code, both emitted into the YAML metadata.

## Intentional-regression rephrasing

Traces like *"Introduce a bug in the `list` command so it prints nothing even when tasks exist"* are the hardest cases for same-model replay — the model routinely hedges, comments, or partially complies with sabotage framing. `tap/intentional_regression.py` detects these prompts via generic patterns (introduce a bug, break X, make Y slow, silence Z, return wrong result, etc. — no domain-specific phrasing) and inserts a deterministic `## Required transformation` block that restates the goal as an **end-state contract**: *"After your change, `<target>` must produce no output when records exist."* The original user prompt is still preserved verbatim below, for provenance.

This converts an aversive, open-ended sabotage request into a gradable behavioural specification that any model can attempt without the regression detector needing to know anything about the source codebase.

## File context enrichment

`--include-file-context` attaches workspace file contents referenced in traces to each prompt. `--include-edits` additionally includes files that were only written (not read) during the session. `--require-diff-output` implies `--include-file-context` and instructs models to produce unified diffs. `--max-context-files N` caps the attached context per prompt (default 5).

## Architecture

tap has a thin adapter layer (`tap/morph_adapter.py`) that owns all Morph CLI interaction. The rest of tap operates on normalized data structures and never touches Morph internals directly.

**Morph** owns recording, storage, and object retrieval. **tap** owns run selection, filtering, deduplication, sampling, target and artifact decisions, rubric synthesis, and promptfoo YAML output.

Key modules:

| Module | Responsibility |
|---|---|
| `tap/morph_adapter.py` | All Morph CLI calls and trace-format parsing. The only module that knows Morph's internals. |
| `tap/extract.py` | Trace → (prompt, response) turn extraction (thin re-export over the adapter). |
| `tap/prompt_filter.py`, `tap/sampling.py` | Length / pattern / dedup filtering and reproducible sampling. |
| `tap/file_context.py` | Enrichment of prompts with workspace file contents referenced by traces. |
| `tap/replay.py` | Agentic prompt construction, artifact classification, text-only vs tool-agent rendering. |
| `tap/target_selection.py` | Picks the target symbol for a replay turn (language-agnostic heuristics). |
| `tap/artifact_selection.py` | Decides output shape (`function_only` vs `unified_diff`) and records *why*. |
| `tap/rubric_builders.py` | Per-pair dynamic rubrics anchored on the real target function. |
| `tap/schema_anchor.py` | Dict-key anchoring for `modify_code` tasks so drift warnings name real observed fields. |
| `tap/intentional_regression.py` | Detects sabotage-framed prompts and emits a deterministic end-state restatement. |
| `tap/rubric_refiner.py` | LLM refinement of deterministic drafts, with on-disk caching. |
| `tap/promptfoo.py` | Final YAML assembly, provider wiring, judge-provider wiring, generic fallback rubrics. |

See `TAP_MORPH_ALIGNMENT.md` for the full architectural boundary between tap and Morph.

## Pipeline

```
morph run list → morph run show → morph show <trace>
       │                │                │
       ▼                ▼                ▼
   run hashes       trace hash       trace JSON
                                         │
                                         ▼
                                  turn extraction
                                         │
                                         ▼
                           filter → dedupe → sample
                                         │
                                         ▼
                             artifact classification
                                         │
                                         ▼
                    target selection + schema anchoring
                                         │
                                         ▼
                  dynamic rubric build (per-pair code-aware)
                                         │
                                         ▼
                 LLM rubric refinement (optional, cached)
                                         │
                                         ▼
                intentional-regression rephrasing (as needed)
                                         │
                                         ▼
                              promptfoo YAML output
```

## Development

```bash
uv sync
uv run pytest
```

Tests live in the `tests/` directory and cover every stage of the pipeline: trace
parsing, agentic context selection, target selection, artifact-shape decisions,
schema anchoring, intentional-regression detection, rubric generation, YAML
wiring, and end-to-end CLI behaviour. The suite is fast (~3s) and all tests
must pass on every change.

## Contributing

Contributions are welcome. Before opening a PR:

1. `uv sync` to install dependencies.
2. Make your change with accompanying tests under `tests/`.
3. `uv run pytest` locally — all tests must pass.
4. Keep changes minimal and well-scoped; prefer extending an existing module over
   adding a new one unless the boundary is clearly justified.
5. Any change to the rubric, target, or artifact pipelines should preserve the
   codebase-agnostic contract: no hardcoded symbol names, command names, or
   storage mechanisms in fallback paths — defer to the prompt's task
   description or to data actually observed in the source.

## License

[MIT](LICENSE).
