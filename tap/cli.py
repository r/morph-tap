"""Click CLI entrypoint."""

from __future__ import annotations

import logging
import os
from collections.abc import Callable
from typing import Any

import click
from dotenv import find_dotenv, load_dotenv

from tap import __version__
from tap.file_context import enrich_pairs_with_file_context
from tap.morph_adapter import CollectResult, MorphClient
from tap.prompt_filter import (
    filter_pairs,
    parse_include_patterns,
    parse_skip_patterns,
)
from tap.prompt_normalize import deduplicate_pairs
from tap.preview import preview_pairs
from tap.promptfoo import (
    build_judge_provider,
    build_ollama_provider,
    generate_promptfoo_config,
    parse_provider,
)
from tap.sampling import sample_pairs
from tap.summary import compute_summary_stats, format_summary_report
from tap.time_window import parse_time_input
from tap.utils import configure_tap_logging, write_output

logger = logging.getLogger(__name__)

_MORPH_CLIENT: MorphClient | None = None


def _get_client() -> MorphClient:
    assert _MORPH_CLIENT is not None, "MorphClient not initialized (cli group not invoked)"
    return _MORPH_CLIENT


F = Callable[..., Any]


def _stack(*decorators: Callable[[F], F]) -> Callable[[F], F]:
    """Return a decorator that applies the given decorators bottom-up.

    Click options register bottom-up on the wrapped function, so the call
    order here matches the visual top-to-bottom order in command code.
    """

    def wrap(func: F) -> F:
        for dec in reversed(decorators):
            func = dec(func)
        return func

    return wrap


common_debug_option = click.option(
    "--debug",
    is_flag=True,
    help="Enable DEBUG logging (default: INFO).",
)

common_time_window_options = _stack(
    click.option(
        "--since",
        default=None,
        metavar="WHEN",
        help=(
            "Include traces with first-event time on or after WHEN "
            "(ISO or relative, e.g. 7d, 24h)."
        ),
    ),
    click.option(
        "--until",
        default=None,
        metavar="WHEN",
        help=(
            "Include traces with first-event time on or before WHEN "
            "(ISO or relative)."
        ),
    ),
)

common_prompt_filter_options = _stack(
    click.option(
        "--min-length",
        default=50,
        show_default=True,
        type=click.IntRange(min=0),
        help="Minimum stripped prompt length (shorter prompts are excluded).",
    ),
    click.option(
        "--skip-patterns",
        "skip_patterns_csv",
        default="commit,push,format,lint",
        show_default=True,
        help=(
            "Comma-separated substrings; prompts containing any "
            '(case-insensitive) are excluded. Use "" to disable.'
        ),
    ),
)


def _parse_since_until(
    since: str | None, until: str | None
) -> tuple[Any, Any] | None:
    """Return (since_dt, until_dt) or None if validation failed (messages printed)."""
    since_dt = None
    until_dt = None
    if since is not None:
        try:
            since_dt = parse_time_input(since)
        except ValueError as e:
            click.echo(f"Error: invalid --since {since!r}: {e}", err=True)
            return None
    if until is not None:
        try:
            until_dt = parse_time_input(until)
        except ValueError as e:
            click.echo(f"Error: invalid --until {until!r}: {e}", err=True)
            return None
    if since_dt is not None and until_dt is not None:
        if since_dt > until_dt:
            click.echo("Error: --since must be on or before --until.", err=True)
            return None
    return since_dt, until_dt


@click.group()
@click.version_option(__version__, "--version", "-V", prog_name="tap")
@click.option(
    "--workspace",
    default=None,
    type=click.Path(
        exists=True, file_okay=False, dir_okay=True, path_type=str
    ),
    metavar="PATH",
    help="Use this Morph workspace path for all `morph` commands.",
)
def cli(workspace: str | None) -> None:
    """tap — read Morph runs/traces for downstream eval tooling."""
    # Load a local .env so users can put OPENAI_API_KEY=... in a file
    # instead of exporting it in every shell.  ``override=False`` keeps
    # an already-exported env var winning over .env.  ``usecwd=True``
    # resolves from the invoking shell's cwd rather than from the
    # installed tap package directory — that is what users expect when
    # they run ``tap extract`` from their project root.
    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path, override=False)
    global _MORPH_CLIENT
    _MORPH_CLIENT = MorphClient(workspace=workspace)


@cli.command("extract")
@click.option(
    "--provider",
    "provider_specs",
    multiple=True,
    default=(),
    metavar="SPEC",
    help=(
        "Generation provider spec (repeatable). Preferred: ollama:qwen3-coder:30b, "
        "openai:gpt-5.4, or with URL override ollama:qwen3-coder:30b=http://127.0.0.1:11434. "
        "Legacy NAME=BASE_URL is still supported."
    ),
)
@click.option(
    "--ollama-model",
    "ollama_models",
    multiple=True,
    default=(),
    metavar="MODEL",
    help="Ollama model name for native promptfoo provider (repeatable). Example: qwen3-coder:30b.",
)
@click.option(
    "--ollama-base-url",
    default=None,
    metavar="URL",
    help="Optional Ollama base URL (defaults to promptfoo/Ollama localhost behavior).",
)
@click.option(
    "--judge-provider",
    default=None,
    metavar="NAME",
    help="Enable llm-rubric assertions with a remote judge provider (currently: openai).",
)
@click.option(
    "--judge-model",
    default="gpt-5.4",
    show_default=True,
    metavar="MODEL",
    help="Judge model for --judge-provider (used by llm-rubric assertions).",
)
@click.option(
    "--judge-api-key-env",
    default="OPENAI_API_KEY",
    show_default=True,
    metavar="ENV_VAR",
    help="Environment variable name used for judge API key.",
)
@click.option(
    "--output",
    "-o",
    "output_path",
    default=None,
    type=click.Path(dir_okay=False, path_type=str),
    help="Write generated promptfoo YAML to this path. Not required with --preview.",
)
@common_debug_option
@common_time_window_options
@common_prompt_filter_options
@click.option(
    "--include-patterns",
    "include_patterns_values",
    multiple=True,
    default=(),
    help=(
        "Include only prompts containing these substrings "
        "(case-insensitive). Repeat flag or pass comma-separated values."
    ),
)
@click.option(
    "--max-prompts",
    default=None,
    type=click.IntRange(min=1),
    metavar="N",
    help="Randomly sample at most N pairs after deduplication (reproducible seed). Omit to use all.",
)
@click.option(
    "--preview",
    is_flag=True,
    help="Print a sample of prompts to stdout; do not write YAML (no --output or --provider required).",
)
@click.option(
    "--preview-count",
    default=10,
    show_default=True,
    type=click.IntRange(min=1),
    metavar="N",
    help="Number of prompts to show with --preview (capped by available prompts).",
)
@click.option(
    "--include-file-context",
    is_flag=True,
    help="Attach workspace file contents referenced in traces to each prompt for grounded evaluation.",
)
@click.option(
    "--include-edits",
    is_flag=True,
    help="Also include file_edit events when --include-file-context is set.",
)
@click.option(
    "--max-context-files",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
    metavar="N",
    help="Maximum number of file contexts to attach per prompt (requires --include-file-context).",
)
@click.option(
    "--require-diff-output",
    is_flag=True,
    help="Instruct models to produce unified diff output and evaluate patch quality (implies --include-file-context).",
)
@click.option(
    "--replay-mode",
    type=click.Choice(["oneshot", "agentic"], case_sensitive=False),
    default="oneshot",
    show_default=True,
    help=(
        "Prompt construction mode. "
        "'oneshot' extracts the user prompt only (default). "
        "'agentic' reconstructs richer session context including file reads, "
        "tool outputs, prior assistant reasoning, and errors."
    ),
)
@click.option(
    "--replay-target",
    type=click.Choice(["text_only", "tool_agent"], case_sensitive=False),
    default="text_only",
    show_default=True,
    help=(
        "How to render agentic replay prompts. "
        "'text_only' (default) is correct for a plain chat-completion "
        "provider: turns are classified per artifact type and prompts "
        "carry an explicit required output format. "
        "'tool_agent' is the legacy full-session render reserved for "
        "future tool-using evaluators."
    ),
)
@click.option(
    "--include-create-code",
    is_flag=True,
    default=False,
    help=(
        "Include CREATE_CODE turns in text-only replay evals. Default "
        "is off because whole-file creation is far less faithful and "
        "harder to judge fairly than modify/fix diff turns — a text-"
        "only model has to reconstruct a multi-file layout from one "
        "prompt with no tooling. Enable this only for a create-code-"
        "focused benchmark."
    ),
)
@click.option(
    "--fix-bug-output-mode",
    type=click.Choice(
        ["auto", "function_only", "unified_diff"], case_sensitive=False
    ),
    default="auto",
    show_default=True,
    help=(
        "Output contract for FIX_BUG artifact text-only replay tests. "
        "'auto' (default) picks 'function_only' for tiny localized "
        "single-function repairs and 'unified_diff' otherwise."
    ),
)
@click.option(
    "--modify-code-output-mode",
    type=click.Choice(
        ["auto", "function_only", "unified_diff"], case_sensitive=False
    ),
    default="auto",
    show_default=True,
    help=(
        "Output contract for MODIFY_CODE artifact text-only replay "
        "tests. Same choices as --fix-bug-output-mode."
    ),
)
@click.option(
    "--llm-refine-rubrics/--no-llm-refine-rubrics",
    "llm_refine_rubrics",
    default=True,
    show_default=True,
    help=(
        "Rewrite each deterministic rubric with an OpenAI model so "
        "PASS/FAIL conditions are code-aware (requires OPENAI_API_KEY "
        "from .env or the environment). Disable with "
        "--no-llm-refine-rubrics for fully deterministic output."
    ),
)
@click.option(
    "--llm-refine-model",
    default=None,
    metavar="MODEL",
    help=(
        "Model used for rubric refinement (default: gpt-5.4). Ignored "
        "when --no-llm-refine-rubrics is passed."
    ),
)
def extract(
    provider_specs: tuple[str, ...],
    ollama_models: tuple[str, ...],
    ollama_base_url: str | None,
    judge_provider: str | None,
    judge_model: str,
    judge_api_key_env: str,
    output_path: str | None,
    debug: bool,
    since: str | None,
    until: str | None,
    min_length: int,
    include_patterns_values: tuple[str, ...],
    skip_patterns_csv: str,
    max_prompts: int | None,
    preview: bool,
    preview_count: int,
    include_file_context: bool,
    include_edits: bool,
    max_context_files: int,
    require_diff_output: bool,
    replay_mode: str,
    replay_target: str,
    include_create_code: bool,
    fix_bug_output_mode: str,
    modify_code_output_mode: str,
    llm_refine_rubrics: bool,
    llm_refine_model: str | None,
) -> None:
    """List runs, fetch traces, extract pairs, and write a promptfoo config YAML."""
    configure_tap_logging(debug=debug)
    client = _get_client()

    if require_diff_output:
        include_file_context = True

    if not preview:
        if not provider_specs and not ollama_models:
            click.echo(
                "Error: at least one generation provider is required "
                "(use --provider and/or --ollama-model) unless --preview is set.",
                err=True,
            )
            raise SystemExit(1)
        if not output_path:
            click.echo(
                "Error: --output is required unless --preview is set.",
                err=True,
            )
            raise SystemExit(1)
    elif output_path:
        click.echo(
            "Preview mode enabled — skipping file output",
            err=True,
        )

    if not MorphClient.ensure_available():
        raise SystemExit(1)

    provider_dicts: list[dict[str, Any] | str] = []
    judge_provider_id: str | None = None
    if not preview:
        for spec in provider_specs:
            try:
                provider_dicts.append(
                    parse_provider(spec, ollama_base_url=ollama_base_url)
                )
            except ValueError as e:
                click.echo(f"Error: {e}", err=True)
                raise SystemExit(1) from e
        for model in ollama_models:
            try:
                provider_dicts.append(
                    build_ollama_provider(model, base_url=ollama_base_url)
                )
            except ValueError as e:
                click.echo(f"Error: {e}", err=True)
                raise SystemExit(1) from e
        if judge_provider is not None:
            try:
                judge_provider_id = build_judge_provider(
                    provider=judge_provider,
                    model=judge_model,
                    api_key_env_var=judge_api_key_env,
                )
            except ValueError as e:
                click.echo(f"Error: {e}", err=True)
                raise SystemExit(1) from e

    parsed = _parse_since_until(since, until)
    if parsed is None:
        raise SystemExit(1)
    since_dt, until_dt = parsed
    date_filter_active = since_dt is not None or until_dt is not None

    result = client.collect_pairs(
        since_dt,
        until_dt,
        include_file_context=include_file_context,
        include_edits=include_edits,
        max_context_files=max_context_files,
        replay_mode=replay_mode,
    )
    if result is None:
        logger.warning("event=extract_abort reason=run_list_failed")
        click.echo("Could not list runs; aborting.", err=True)
        raise SystemExit(1)

    run_hashes = result.run_hashes
    traces_loaded = result.traces_loaded
    skipped_runs = result.skipped_runs
    skipped_traces_date = result.skipped_traces_date_filter
    skipped_traces_fetch = result.skipped_traces_fetch_parse
    traces_without_pairs = result.traces_without_pairs
    runs_with_trace = result.runs_with_trace
    traces_after_date_filter = result.traces_after_date_filter
    all_pairs = result.pairs

    click.echo(f"Runs listed: {len(run_hashes)}", err=True)

    if include_file_context:
        workspace = client.workspace or os.getcwd()
        enriched = enrich_pairs_with_file_context(
            all_pairs,
            workspace,
            max_files=max_context_files,
        )
        logger.info(
            "event=file_context_enrichment enriched=%d total=%d workspace=%s",
            enriched, len(all_pairs), workspace,
        )
        if enriched:
            click.echo(
                f"File context: attached to {enriched}/{len(all_pairs)} pair(s) "
                f"from {workspace}",
                err=True,
            )
        else:
            click.echo(
                "File context: no file references found in responses "
                "(prompts will be unchanged).",
                err=True,
            )

    logger.info("Found %d traces", traces_loaded)
    if date_filter_active:
        logger.info("After date filtering: %d traces", traces_after_date_filter)

    include_patterns = parse_include_patterns(include_patterns_values)
    skip_patterns = parse_skip_patterns(skip_patterns_csv)
    filtered_pairs, pf_stats = filter_pairs(
        all_pairs,
        min_length,
        skip_patterns,
        include_patterns=include_patterns,
    )
    logger.info("Extracted %d pairs", pf_stats.total)
    logger.info("After prompt filtering: %d pairs", pf_stats.remaining)
    logger.info("Skipped %d for include patterns", pf_stats.skipped_include)
    logger.info("Skipped %d for length", pf_stats.skipped_length)
    logger.info("Skipped %d for skip patterns", pf_stats.skipped_pattern)

    deduped_pairs, dedupe_stats = deduplicate_pairs(filtered_pairs)
    logger.info("After deduplication: %d pairs", dedupe_stats.after)
    logger.info("Removed %d duplicate prompts", dedupe_stats.removed_duplicates)
    if dedupe_stats.dropped_empty_normalized:
        logger.debug(
            "event=dedupe_dropped_empty_normalized count=%d",
            dedupe_stats.dropped_empty_normalized,
        )

    before_sample = len(deduped_pairs)
    final_pairs = sample_pairs(deduped_pairs, max_prompts)
    after_sample = len(final_pairs)
    logger.info("Total prompts before sampling: %d", before_sample)
    logger.info("Total prompts after sampling: %d", after_sample)
    if max_prompts is not None and after_sample < before_sample:
        logger.info(
            "Using %d / %d prompts (sampled)",
            after_sample,
            before_sample,
        )
    else:
        logger.info("Using all %d prompts", after_sample)

    if preview:
        logger.info("Final prompt count: %d", len(final_pairs))
        shown = min(preview_count, len(final_pairs)) if final_pairs else 0
        logger.info("Previewing %d prompts", shown)
        preview_pairs(final_pairs, preview_count)
        click.echo(
            f"Summary: {len(run_hashes)} run(s) listed, "
            f"{runs_with_trace} with a trace id, "
            f"{traces_loaded} trace(s) loaded, "
            f"{len(final_pairs)} pair(s) after filters "
            f"({pf_stats.total} extracted before prompt filters), "
            f"{skipped_runs} run(s) skipped, "
            f"{skipped_traces_date} trace(s) outside date window, "
            f"{skipped_traces_fetch} trace fetch/parse failure(s), "
            f"{traces_without_pairs} trace(s) with no extractable pair. "
            f"(preview only; no file written)",
            err=True,
        )
        return

    yaml_text = generate_promptfoo_config(
        final_pairs,
        provider_dicts,
        judge_provider=judge_provider_id,
        diff_aware=include_file_context,
        patch_mode=require_diff_output,
        replay_mode=replay_mode,
        replay_target=replay_target.lower(),
        include_create_code=include_create_code,
        fix_bug_output_mode=fix_bug_output_mode.lower(),
        modify_code_output_mode=modify_code_output_mode.lower(),
        llm_refine_rubrics=llm_refine_rubrics,
        llm_refine_model=llm_refine_model,
    )
    try:
        write_output(output_path, yaml_text)
    except OSError as e:
        click.echo(
            f"Error: could not write output file {output_path!r}: {e}",
            err=True,
        )
        raise SystemExit(1) from e

    logger.info(
        "event=tests_written tests=%d providers=%d path=%s",
        len(final_pairs),
        len(provider_dicts),
        output_path,
    )

    click.echo(
        f"Wrote {output_path} ({len(provider_dicts)} provider(s), {len(final_pairs)} test(s))."
    )
    if judge_provider_id is not None:
        click.echo(
            "Judge mode enabled: llm-rubric assertions use "
            f"`{judge_provider_id}`. Export `${{{judge_api_key_env}}}` "
            "before running `promptfoo eval`."
        )
    click.echo(
        f"Summary: {len(run_hashes)} run(s) listed, "
        f"{runs_with_trace} with a trace id, "
        f"{traces_loaded} trace(s) loaded, "
        f"{len(final_pairs)} pair(s) in output "
        f"({pf_stats.total} extracted before prompt filters), "
        f"{skipped_runs} run(s) skipped, "
        f"{skipped_traces_date} trace(s) outside date window, "
        f"{skipped_traces_fetch} trace fetch/parse failure(s), "
        f"{traces_without_pairs} trace(s) with no extractable pair.",
        err=True,
    )


@cli.command("summary")
@common_debug_option
@common_time_window_options
@common_prompt_filter_options
@click.option(
    "--top",
    "top_n",
    default=5,
    show_default=True,
    type=click.IntRange(min=1),
    metavar="N",
    help="How many longest prompts to list.",
)
def summary(
    debug: bool,
    since: str | None,
    until: str | None,
    min_length: int,
    skip_patterns_csv: str,
    top_n: int,
) -> None:
    """Print a concise report on Morph traces and extracted prompt/response pairs."""
    configure_tap_logging(debug=debug)
    client = _get_client()

    if not MorphClient.ensure_available():
        raise SystemExit(1)

    parsed = _parse_since_until(since, until)
    if parsed is None:
        raise SystemExit(1)
    since_dt, until_dt = parsed

    result = client.collect_pairs(since_dt, until_dt)
    if result is None:
        logger.warning("event=summary_abort reason=run_list_failed")
        click.echo("Could not list runs; aborting.", err=True)
        raise SystemExit(1)

    if not result.run_hashes:
        click.echo("No runs found from `morph run list`.")
        return

    if result.traces_loaded == 0:
        click.echo(
            "No traces were loaded successfully from the listed runs. "
            f"({len(result.run_hashes)} run(s) listed, "
            f"{result.skipped_runs} run(s) skipped before trace fetch.)"
        )
        return

    logger.info("event=runs_found count=%d", len(result.run_hashes))
    logger.info("event=traces_loaded count=%d", result.traces_loaded)

    skip_patterns = parse_skip_patterns(skip_patterns_csv)
    filtered_pairs, pf_stats = filter_pairs(
        result.pairs, min_length, skip_patterns
    )
    logger.info("event=pairs_extracted count=%d", pf_stats.total)
    logger.info("event=pairs_after_prompt_filter count=%d", pf_stats.remaining)
    if pf_stats.skipped_length and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "event=prompt_filter_skipped_length count=%d",
            pf_stats.skipped_length,
        )
    if pf_stats.skipped_pattern and logger.isEnabledFor(logging.DEBUG):
        logger.debug(
            "event=prompt_filter_skipped_pattern count=%d",
            pf_stats.skipped_pattern,
        )

    deduped_pairs, dedupe_stats = deduplicate_pairs(filtered_pairs)
    logger.info("event=pairs_after_deduplication count=%d", dedupe_stats.after)
    if dedupe_stats.dropped_empty_normalized:
        logger.debug(
            "event=dedupe_dropped_empty_normalized count=%d",
            dedupe_stats.dropped_empty_normalized,
        )

    stats = compute_summary_stats(
        runs_found=len(result.run_hashes),
        traces_loaded=result.traces_loaded,
        trace_timestamps_utc=result.trace_timestamps_utc,
        pairs_extracted=pf_stats.total,
        after_prompt_filter=pf_stats.remaining,
        after_deduplication=dedupe_stats.after,
        deduped_pairs=deduped_pairs,
        top_n=top_n,
    )
    click.echo(format_summary_report(stats))
