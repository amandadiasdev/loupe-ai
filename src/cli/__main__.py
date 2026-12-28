"""Command-line interface for LoupeAI — PR dataset analysis with LLM enrichment.

Problem: analysts need a scriptable, interactive way to run the full pipeline
without launching the Streamlit GUI.
Approach: argparse subcommands for batch analysis and individual classifier
testing, rich for styled terminal output, prompt_toolkit for interactive
file-path selection with autocomplete.
"""

import argparse
import logging
import threading
from collections import deque
from contextlib import contextmanager
from itertools import starmap
from pathlib import Path
from typing import Callable, Iterator, Optional
from functools import partial

from dotenv import load_dotenv
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.rule import Rule
from rich.table import Table
from rich.text import Text

load_dotenv()

from src.core.constants import (
    CLARITY_STYLE,
    NATURE_STYLE,
    TYPE_STYLE,
    PROJECT_TYPES,
    CONTRIBUTION_NATURES,
    CLARITY_LEVELS,
)
from src.core.types import AnalysisReport, EnrichedPRComment
from src.effects.ingestion import DATASET_FILE, DATASET_SLUG, download_dataset, ingest_from_path
from src.effects.agent.classifiers import (
    classify_contribution_nature,
    classify_project_type,
    evaluate_description_clarity,
)
from src.effects.hashing import hash_file
from src.effects.persistence import load_report
from src.pipeline.runner import run_pipeline
from src.pipeline.stages import enrich_stage, filter_stage
from src.core.cleaning import clean_stage

_REPORT_CACHE_DIR = Path("cache/analyzes")

_out = Console()
_err = Console(stderr=True)


@contextmanager
def _spinner(message: str) -> Iterator[None]:
    """Context manager that shows a transient spinner on stderr while the block runs.

    Args:
        message (str): description displayed next to the spinner.

    Returns: None
    """
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=_err,
        transient=True,
    ) as progress:
        progress.add_task(message, total=None)
        yield


def _styled(value: Optional[str], style_map: dict[str, str]) -> Text:
    """Returns a rich Text cell colored by style_map, or dim white for unknowns.

    Args:
        value (Optional[str]): classification label, may be None.
        style_map (dict[str, str]): mapping of label → rich color string.

    Returns:
        text (Text): styled rich Text instance.
    """
    label = value or "unknown"
    return Text(label, style=style_map.get(label, "dim white"))


def _render_records_table(enriched: tuple[EnrichedPRComment, ...]) -> None:
    """Prints enriched records as a color-coded rich table to stdout.

    Args:
        enriched (tuple[EnrichedPRComment, ...]): enriched records to display.

    Returns: None
    """
    table = Table(
        title=f"[bold]Enriched PR Comments[/bold] — {len(enriched)} total",
        box=box.ROUNDED,
        show_lines=True,
        header_style="bold blue",
        border_style="magenta",
    )
    table.add_column("#", style="dim", width=4, justify="right")
    table.add_column("Project Type", min_width=12)
    table.add_column("Contribution Nature", min_width=18)
    table.add_column("Clarity", min_width=10)

    deque(
        starmap(
            lambda i, r: table.add_row(
                str(i),
                _styled(r.project_type, TYPE_STYLE),
                _styled(r.contribution_nature, NATURE_STYLE),
                _styled(r.description_clarity, CLARITY_STYLE),
            ),
            enumerate(enriched, 1),
        ),
        maxlen=0,
    )

    _out.print(table)


def _build_distribution_table(dimension: tuple) -> tuple[str, Table]:
    """Builds a rich Table with the frequency distribution for one classification dimension.

    Args:
        dimension (tuple): (title, style_map, distribution) triple where distribution
            is a tuple[tuple[str, int], ...] already computed by compute_report.

    Returns:
        title (str): section heading to print as a Rule before the table.
        table (Table): populated rich Table ready to print.
    """
    title, style_map, counts = dimension
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")
    table.add_column("Category")
    table.add_column("Count", justify="right", style="bold")
    deque(starmap(lambda key, count: table.add_row(_styled(key, style_map), str(count)), counts), maxlen=0)
    return title, table


def _build_mean_table(
    *,
    title: str,
    rows: tuple,
    value_label: str,
) -> tuple[str, Table]:
    """Builds a rich Table for grouped mean metrics.

    Args:
        title (str): section title associated with the table.
        rows (tuple): tuple of grouped metric rows.
        value_label (str): numeric metric column label.

    Returns:
        tuple[str, Table]: title and populated rich table.
    """
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")

    table.add_column("Language")
    table.add_column(value_label, justify="right", style="bold")

    deque(
        starmap(
            lambda language, value: table.add_row(language, f"{value:.1f}"),
            rows,
        ),
        maxlen=0,
    )

    return title, table


def _build_clarity_table(
    *,
    title: str,
    category_label: str,
    rows: tuple,
) -> tuple[str, Table]:
    """Builds a rich Table for grouped clarity metrics.

    Args:
        title (str): section title associated with the table.
        category_label (str): grouping column label.
        rows (tuple): grouped clarity distributions.

    Returns:
        tuple[str, Table]: title and populated rich table.
    """
    table = Table(box=box.SIMPLE_HEAD, header_style="bold")

    table.add_column(category_label)
    table.add_column("Clarity")
    table.add_column("Count", justify="right", style="bold")

    def add_category(item: tuple) -> None:
        category, clarity_counts = item

        deque(
            starmap(
                lambda clarity, count: table.add_row(
                    category,
                    clarity,
                    str(count),
                ),
                clarity_counts,
            ),
            maxlen=0,
        )

    deque(map(add_category, rows), maxlen=0)

    return title, table


def _render_summary(report: AnalysisReport) -> None:
    """Prints frequency distributions for each classification dimension.

    Args:
        report (AnalysisReport): aggregated report produced by compute_report.

    Returns: None
    """
    dimensions = (
        ("Project Type", TYPE_STYLE, report.project_type_distribution),
        ("Contribution Nature", NATURE_STYLE, report.contribution_nature_distribution),
        ("Description Clarity", CLARITY_STYLE, report.clarity_distribution),
    )

    def _print_section(dim: tuple) -> None:
        title, table = _build_distribution_table(dimension=dim)
        _out.print(Rule(f"[bold]{title} Distribution[/bold]", style="blue"))
        _out.print(table)

    deque(map(_print_section, dimensions), maxlen=0)

    mean_dimensions = (
        (
            report.mean_body_length_by_language,
            "Mean Body Length by Language",
            "Mean Chars",
        ),
        (
            report.mean_word_count_by_language,
            "Mean Word Count by Language",
            "Mean Words",
        ),
    )

    def _print_mean_section(section: tuple) -> None:
        rows, title, value_label = section

        if not rows:
            return

        title, table = _build_mean_table(
            title=title,
            rows=rows,
            value_label=value_label,
        )

        _out.print(Rule(f"[bold]{title}[/bold]", style="blue"))
        _out.print(table)

    deque(map(_print_mean_section, mean_dimensions), maxlen=0)

    clarity_dimensions = (
        (
            report.clarity_by_language,
            "Clarity by Language",
            "Language",
        ),
        (
            report.clarity_by_project_type,
            "Clarity by Project Type",
            "Project Type",
        ),
    )

    def _print_clarity_section(section: tuple) -> None:
        rows, title, category_label = section

        if not rows:
            return

        title, table = _build_clarity_table(
            title=title,
            category_label=category_label,
            rows=rows,
        )

        _out.print(Rule(f"[bold]{title}[/bold]", style="blue"))
        _out.print(table)

    deque(map(_print_clarity_section, clarity_dimensions), maxlen=0)


def _validate_filters(args: argparse.Namespace) -> None:
    """Prints a warning to stderr for each filter value not in the canonical set."""
    filter_checks = [
        ("--filter-type", getattr(args, "filter_type", None), PROJECT_TYPES),
        ("--filter-nature", getattr(args, "filter_nature", None), CONTRIBUTION_NATURES),
        ("--filter-clarity", getattr(args, "filter_clarity", None), CLARITY_LEVELS),
    ]

    def check_and_print(item: tuple) -> None:
        flag, val, canonical_set = item
        if val is not None and val not in canonical_set:
            valid = ", ".join(sorted(canonical_set))
            _err.print(f'[yellow]⚠[/yellow] Unknown {flag}: "{val}". Valid values: {valid}')

    deque(map(check_and_print, filter_checks), maxlen=0)


def _render_active_filters(args: argparse.Namespace) -> None:
    """Prints a Rich panel listing active filters to stderr, if any filter is set."""
    filter_definitions = [
        ("type", getattr(args, "filter_type", None), lambda v: _styled(v, TYPE_STYLE)),
        ("nature", getattr(args, "filter_nature", None), lambda v: _styled(v, NATURE_STYLE)),
        ("clarity", getattr(args, "filter_clarity", None), lambda v: _styled(v, CLARITY_STYLE)),
        ("language", getattr(args, "filter_language", None), lambda v: Text(v, style="white")),
    ]

    filters = [(label, style_fn(val)) for label, val, style_fn in filter_definitions if val is not None]

    if not filters:
        return

    table = Table(show_header=False, box=None, padding=(0, 1))
    table.add_column("field", style="dim", width=10)
    table.add_column("value")

    deque(map(lambda row: table.add_row(*row), filters), maxlen=0)

    panel = Panel.fit(
        table,
        title="Active filters",
        title_align="left",
        border_style="gray50",
        box=box.ROUNDED,
    )
    _err.print(panel)


def _build_stages(
    *,
    language: Optional[str],
    min_body_length: int,
) -> tuple[Callable, ...]:
    """Builds the pipeline stages tuple, inserting filter_stage when language or min_body_length is set.

    filter_stage runs before the LLM (pre-enrichment), so it avoids wasting API calls
    on records that would be discarded anyway.

    Args:
        language (Optional[str]): keep only records whose file extension maps to this language.
        min_body_length (int): discard records whose body is shorter than this.

    Returns:
        stages (tuple[Callable, ...]): tuple passed directly to run_pipeline.
    """
    return (
        (clean_stage, partial(filter_stage, language=language, min_body_length=min_body_length), enrich_stage)
        if language is not None or min_body_length > 0
        else (clean_stage, enrich_stage)
    )


def _esc_bindings():
    """Returns prompt_toolkit key bindings that map Escape to an empty-string exit."""
    from prompt_toolkit.key_binding import KeyBindings

    kb = KeyBindings()

    @kb.add("escape")
    def _abort(event):
        event.app.exit(result="")

    return kb


def _ask_path() -> str:
    """Prompts the user for a dataset path with filesystem autocomplete.

    Pressing Escape cancels and returns an empty string.

    Returns:
        path (str): path entered by the user, or "" if cancelled.
    """
    from prompt_toolkit import prompt
    from prompt_toolkit.completion import PathCompleter

    try:
        return prompt(
            "Dataset path (JSON file or directory): ",
            completer=PathCompleter(),
            key_bindings=_esc_bindings(),
        )
    except (KeyboardInterrupt, EOFError):
        return ""


def _ask(label: str, default: str = "") -> str:
    """Prompts the user for a text value via prompt_toolkit.

    Pressing Escape cancels and returns default.

    Args:
        label (str): text shown before the input cursor.
        default (str): value returned if cancelled or empty input.

    Returns:
        value (str): user input, or default if empty/cancelled.
    """
    from prompt_toolkit import prompt

    try:
        value = prompt(f"{label}: ", key_bindings=_esc_bindings()).strip()
    except (KeyboardInterrupt, EOFError):
        return default
    return value or default


_MENU_OPTIONS = (
    ("analyze", "Analyze a dataset"),
    ("classify-project", "Classify — project type"),
    ("classify-nature", "Classify — contribution nature"),
    ("classify-clarity", "Classify — description clarity"),
    ("download", "Download dataset"),
)


def _collect_analyze_args() -> argparse.Namespace:
    """Prompts for analyze inputs and returns a populated Namespace.

    Returns:
        args (argparse.Namespace): namespace with path and limit.
    """
    path = _ask_path()
    limit_raw = _ask("Max records (Enter for all)", default="")
    return argparse.Namespace(
        command="analyze", path=path or None, limit=int(limit_raw) if limit_raw.isdigit() else None
    )


def _run_interactive_menu() -> None:
    """Shows a numbered menu and dispatches to the chosen command interactively.

    Handles input validation with descriptive error feedback for non-numeric or
    out-of-bounds choices, supports silent cancellation via Escape on any prompt,
    and initializes default filter flags for the analysis subcommand namespace.

    Returns:
        None
    """
    _out.print()
    for i, (_, label) in enumerate(_MENU_OPTIONS, 1):
        _out.print(f"  [bold]{i}[/bold]  {label}")
    _out.print(f"  [bold]0[/bold]  Exit")
    _out.print()

    raw = _ask("›")
    if not raw:
        return

    if not raw.isdigit():
        _err.print("[bright_magenta]✗[/bright_magenta] Invalid input — enter a number between 1 and 5, or 0 to exit.")
        return

    choice = int(raw)
    if choice == 0:
        return
    if choice < 1 or choice > len(_MENU_OPTIONS):
        _err.print("[bright_magenta]✗[/bright_magenta] Invalid input — enter a number between 1 and 5, or 0 to exit.")
        return

    command, _ = _MENU_OPTIONS[choice - 1]
    entry = _COMMANDS.get(command)
    if entry is None:
        return

    collector, handler = entry
    handler(collector())


def _run_analyze(args: argparse.Namespace) -> None:
    """Orchestrates the full analysis pipeline: ingest → filter → enrich → output.

    Checks the report disk cache first. On a hit the pipeline is skipped
    entirely and only the summary is shown. On a miss, dynamic pipeline stages
    are built based on pre-LLM filters, the full enrichment runs with post-LLM
    semantic filters via run_pipeline, and the summary is rendered.

    Args:
        args (argparse.Namespace): parsed CLI arguments containing path, limit,
            filter_type, filter_nature, filter_clarity, filter_language,
            and min_body_length.

    Returns: None
    """
    path = args.path or _ask_path()
    if not path:
        return

    _validate_filters(args=args)
    _render_active_filters(args=args)

    if not Path(path).exists():
        _err.print(f"[bright_magenta]✗[/bright_magenta] File not found: {path}")
        _err.print("  Tip: run 'loupeai download' to get the dataset.")
        return

    cache_key = f"{hash_file(Path(path))}_{args.limit}_{getattr(args, 'filter_type', None)}_{getattr(args, 'filter_nature', None)}_{getattr(args, 'filter_clarity', None)}_{getattr(args, 'filter_language', None)}_{getattr(args, 'min_body_length', 0)}"
    cached_report = load_report(key=cache_key, cache_dir=_REPORT_CACHE_DIR)
    if cached_report is not None:
        _err.print(f"[blue]✓[/blue] Loaded cached report for [bold]{path}[/bold].")
        _render_summary(cached_report)
        return

    stages = _build_stages(
        language=getattr(args, "filter_language", None),
        min_body_length=getattr(args, "min_body_length", 0),
    )

    try:
        with _spinner(f"Reading and enriching records from [blue]{path}[/blue]..."):
            stream = ingest_from_path(path_str=path)
            report = run_pipeline(
                records=stream,
                limit=args.limit,
                stages=stages,
                cache_key=cache_key,
                project_type=getattr(args, "filter_type", None),
                contribution_nature=getattr(args, "filter_nature", None),
                clarity=getattr(args, "filter_clarity", None),
            )

    except ValueError as exc:
        _err.print(f"[bright_magenta]✗[/bright_magenta] Invalid dataset: [bold]{exc}[/bold]")
        return
    except Exception as exc:
        _err.print(f"[bright_magenta]✗[/bright_magenta] Pipeline failed: [bold]{exc}[/bold]")
        _err.print("[grey50]Check your API key and dataset format.[/grey50]")
        return

    _err.print(f"[blue]✓[/blue] Pipeline analysis complete.")
    _render_summary(report=report)


def _print_classification_panel(result: str, title: str, style: str) -> None:
    """Prints a Rich Panel with the classification result and its associated color.

    Args:
        result (str): classification label returned by the LLM.
        title (str): panel title displayed on the border.
        style (str): Rich color string used for the text and border.

    Returns: None
    """
    _out.print(Panel(f"[bold {style}]{result}[/bold {style}]", title=title, border_style=style))


def _run_classify_project(args: argparse.Namespace) -> None:
    """Classifies a single repository by project type and prints the result.

    Args:
        args (argparse.Namespace): parsed args with repo.

    Returns: None
    """
    with _spinner(f"Classifying repository [blue]{args.repo}[/blue]..."):
        result = classify_project_type(repo_name=args.repo)
    _print_classification_panel(result=result, title="Project Type", style="blue")


def _run_classify_nature(args: argparse.Namespace) -> None:
    """Classifies a single PR by contribution nature and prints the result.

    Args:
        args (argparse.Namespace): parsed args with title and body.

    Returns: None
    """
    with _spinner("Classifying contribution nature..."):
        result = classify_contribution_nature(pr_title=args.title, pr_body=args.body)
    _print_classification_panel(result=result, title="Contribution Nature", style="magenta")


def _run_classify_clarity(args: argparse.Namespace) -> None:
    """Evaluates the description clarity of a single PR and prints the result.

    Args:
        args (argparse.Namespace): parsed args with body.

    Returns: None
    """
    with _spinner("Evaluating description clarity..."):
        result = evaluate_description_clarity(pr_body=args.body)
    _print_classification_panel(result=result, title="Description Clarity", style=CLARITY_STYLE.get(result, "white"))


def _run_download(args: argparse.Namespace) -> None:
    """Downloads the Kaggle PR dataset to disk if not already present.

    Runs the download in a daemon thread so Rich can render a live MB counter
    in the main thread. Kaggle's tqdm is suppressed in non-TTY environments,
    so we poll the destination folder size every second instead.

    Args:
        args (argparse.Namespace): parsed args with destination.

    Returns: None
    """
    destination = Path(args.destination)
    target = DATASET_FILE.split("/")[-1] if DATASET_FILE else f"{DATASET_SLUG} (all files)"
    _err.print(f"Target: [bold]{target}[/bold]")

    result: dict = {"path": None, "error": None}

    def _download() -> None:
        try:
            result["path"] = download_dataset(destination=destination)
        except Exception as exc:
            result["error"] = exc

    thread = threading.Thread(target=_download, daemon=True)
    thread.start()

    def _folder_mb() -> float:
        return sum(f.stat().st_size for f in destination.rglob("*") if f.is_file() and f.suffix != "") / 1024 / 1024

    try:
        with Progress(SpinnerColumn(), TextColumn("{task.description}"), console=_err) as progress:
            task = progress.add_task(f"Downloading to [blue]{destination}[/blue]... 0.0 MB", total=None)
            while thread.is_alive():
                progress.update(task, description=f"Downloading to [blue]{destination}[/blue]... {_folder_mb():.1f} MB")
                thread.join(timeout=1)
    except KeyboardInterrupt:
        _err.print("\n[yellow]⚠[/yellow] Download cancelled.")
        return

    if result["error"] is not None:
        _err.print(f"[bright_magenta]✗[/bright_magenta] Download failed: [bold]{result['error']}[/bold]")
        _err.print("[grey50]Make sure ~/.kaggle/kaggle.json exists with your API credentials.[/grey50]")
        return

    _err.print(f"[blue]✓[/blue] Dataset ready at [bold]{result['path']}[/bold].")


def _run_export(args: argparse.Namespace) -> None:
    """Loads a cached AnalysisReport and saves it to a file in the requested format.
    Resolves the cache key from args.key (direct SHA-256 hex) or recomputes it
    from args.file + args.limit. Saves the report to args.output in the format
    specified by args.format (csv | json | markdown).

    Args:
        args (argparse.Namespace): parsed CLI arguments with fields:
            key (Optional[str]), file (Optional[Path]), limit (int),
            format (str), output (Path).

    Returns: None
    """
    from src.effects.export import to_csv, to_json, to_markdown

    if args.key:
        cache_key = args.key
    elif args.file:
        cache_key = f"{hash_file(Path(args.file))}_{args.limit}_None_None_None_None_0"
    else:
        _err.print("[bright_magenta]✗[/bright_magenta] Must provide --key or --file to export.")
        return

    cached_report = load_report(key=cache_key, cache_dir=_REPORT_CACHE_DIR)
    if not cached_report:
        _err.print(f"[bright_magenta]✗[/bright_magenta] Report not found in cache for key: {cache_key}")
        return

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if args.format == "csv":
        content = to_csv(cached_report)
    elif args.format == "markdown":
        content = to_markdown(cached_report)
    else:
        content = to_json(cached_report)

    output_path.write_text(content, encoding="utf-8")
    _err.print(f"[blue]✓[/blue] Exported report to [bold]{output_path}[/bold] (format: {args.format}).")


_COMMANDS = {
    "analyze": (_collect_analyze_args, _run_analyze),
    "classify-project": (
        lambda: argparse.Namespace(command="classify-project", repo=_ask("Repository (owner/repo)")),
        _run_classify_project,
    ),
    "classify-nature": (
        lambda: argparse.Namespace(
            command="classify-nature", title=_ask("PR comment title"), body=_ask("PR comment body")
        ),
        _run_classify_nature,
    ),
    "classify-clarity": (
        lambda: argparse.Namespace(command="classify-clarity", body=_ask("PR comment body")),
        _run_classify_clarity,
    ),
    "download": (
        lambda: argparse.Namespace(
            command="download", destination=_ask("Destination folder (default data/raw)", default="data/raw")
        ),
        _run_download,
    ),
    "export": (lambda: None, _run_export),
}


def main(args: argparse.Namespace) -> None:
    """Dispatches the chosen subcommand to its handler.

    Args:
        args (argparse.Namespace): parsed CLI arguments.

    Returns: None
    """
    entry = _COMMANDS.get(args.command)
    if entry is None:
        _err.print(f"[bright_magenta]✗[/bright_magenta] Unknown command: [bold]{args.command}[/bold]")
        return
    _, handler = entry
    handler(args)


if __name__ == "__main__":
    _err.print(
        Panel.fit(
            "🔍  [bold magenta]LoupeAI[/bold magenta]  [blue]PR Comment Intelligence CLI[/blue]",
            border_style="magenta",
            padding=(0, 2),
        )
    )

    parser = argparse.ArgumentParser(
        prog="loupeai",
        description="Analyze GitHub PR comment datasets with LLM enrichment.",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Show debug logs (LLM calls, cache hits, etc.)")
    subparsers = parser.add_subparsers(dest="command", required=False)

    analyze_parser = subparsers.add_parser("analyze", help="Run full pipeline on a dataset")
    analyze_parser.add_argument(
        "path",
        nargs="?",
        default=None,
        help="Path to a JSON dataset file or directory (prompted if omitted)",
    )
    analyze_parser.add_argument("--limit", "-l", type=int, default=None, help="Max records to process (omit for all)")
    analyze_parser.add_argument("--filter-type", type=str, default=None)
    analyze_parser.add_argument("--filter-nature", type=str, default=None)
    analyze_parser.add_argument("--filter-clarity", type=str, default=None)
    analyze_parser.add_argument("--filter-language", type=str, default=None)
    analyze_parser.add_argument("--min-body-length", type=int, default=0)

    project_parser = subparsers.add_parser("classify-project", help="Classify a repository by project type")
    project_parser.add_argument("repo", help="Full repository name, e.g. owner/repo")

    nature_parser = subparsers.add_parser("classify-nature", help="Classify a PR comment by contribution nature")
    nature_parser.add_argument("title", help="PR comment title")
    nature_parser.add_argument("body", help="PR comment body")

    clarity_parser = subparsers.add_parser("classify-clarity", help="Evaluate PR comment description clarity")
    clarity_parser.add_argument("body", help="PR comment body")

    download_parser = subparsers.add_parser("download", help="Download the Kaggle PR comment dataset to disk")
    download_parser.add_argument(
        "--destination",
        "-d",
        default="data/raw",
        help="Local folder to save the dataset (default: data/raw)",
    )

    export_parser = subparsers.add_parser("export", help="Export a cached report to file")
    export_parser.add_argument("--key", type=str, default=None, help="SHA-256 cache key from a previous run")
    export_parser.add_argument("--file", type=Path, default=None, help="Dataset file to recompute the cache key")
    export_parser.add_argument("--limit", type=int, default=100, help="Limit used during the original analysis")
    export_parser.add_argument("--format", choices=["csv", "json", "markdown"], default="json", help="Output format")
    export_parser.add_argument("--output", type=Path, required=True, help="Destination file path for the report")

    parsed = parser.parse_args()
    logging.basicConfig(
        level=logging.DEBUG if parsed.verbose else logging.WARNING,
        format="%(asctime)s %(levelname)-8s %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )
    if parsed.command is None:
        _run_interactive_menu()
    else:
        main(args=parsed)
