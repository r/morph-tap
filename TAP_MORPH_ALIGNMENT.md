# Tap / Morph Architectural Boundary

## Ownership

| Morph | tap |
|---|---|
| Recording runs and traces | Run/time-window selection (`--since`, `--until`) |
| Object storage (`.morph/objects/`) | Prompt filtering, dedup, sampling |
| Run/trace retrieval CLI | Provider configuration for promptfoo |
| Behavioral VCS (commit, merge, branch) | Assertion and rubric generation |
| Eval metrics ingestion | promptfoo YAML output |

## Adapter layer: `tap/morph_adapter.py`

`MorphClient` is the single integration point. It encapsulates:

- All `morph` CLI subprocess calls (`run list`, `run show --json`, `show <hash>`)
- Turn extraction from raw trace events (grouping into prompt/response pairs)
- File-context and agentic-context extraction from trace events

The rest of tap works with `CollectResult`, `Turn`, and plain pair dicts.

## Legacy fallbacks

Turn extraction, file-context scanning, and agentic-context reconstruction parse raw trace JSON locally because Morph does not yet expose higher-level APIs for these. All fallback code lives in `morph_adapter.py` and is marked `LEGACY FALLBACK`. When Morph adds structured APIs, only this module needs to change.

## Backward-compatible shims

These modules delegate to `morph_adapter` but preserve old import paths:

| Module | Re-exports |
|---|---|
| `tap.morph` | `set_morph_workspace`, `morph_list_runs`, `morph_run_show_json`, `morph_show_trace` |
| `tap.morph_collect` | `MorphCollectOutcome`, `collect_morph_traces_and_pairs` |
| `tap.extract` | `extract_pairs` |
| `tap.replay` | `extract_agentic_context` (shim), `format_agentic_prompt` (own impl) |
| `tap.file_context` | `extract_file_context` (shim), text extraction and enrichment (own impl) |

## Module map

| Module | Role |
|---|---|
| `morph_adapter` | Morph CLI interaction, trace parsing, normalized types |
| `cli` | Click CLI commands (`extract`, `summary`) |
| `promptfoo` | YAML generation, assertion strategies, provider parsing |
| `rubric_builders` | Deterministic, AST-driven code-specific rubric construction |
| `rubric_refiner` | LLM rewrite of deterministic rubrics, with on-disk cache |
| `prompt_filter` | Length and substring-based prompt filtering |
| `prompt_normalize` | Whitespace normalization, deduplication |
| `sampling` | Deterministic random subsampling |
| `summary` | Stats computation and report formatting |
| `preview` | Human-readable prompt preview output |
| `replay` | Agentic prompt formatting and prefix |
| `file_context` | Text-based file path extraction, workspace file reading, enrichment |
| `time_window` | Relative/ISO time parsing, range filtering |
| `utils` | Subprocess runner, JSON parsing, logging setup |
