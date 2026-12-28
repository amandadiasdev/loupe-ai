"""Higher-order pipeline runner for the LoupeAI analysis pipeline.

Problem: orchestrating clean -> enrich -> aggregate in a single,
configurable entry point that the CLI and GUI can both call.
Approach: run_pipeline applies islice to the raw input stream, then chains all
stages on top of that capped stream via functools.reduce. Because every stage is
lazy, limiting the input is equivalent to limiting LLM calls — enrich_stage only
runs when the next record is consumed.
"""

import itertools
from functools import partial, reduce
from pathlib import Path
from typing import Callable, Optional

from src.core.metrics import compute_report
from src.core.types import AnalysisReport, PRCommentStream
from src.effects.agent.classifiers import reset_llm_counter, set_model
from src.effects.persistence import load_report, save_report
from src.core.cleaning import clean_stage
from src.pipeline.stages import enrich_stage, enrich_filter_stage, filter_stage

_REPORT_CACHE_DIR = Path("cache/analyzes")
# contribution_nature + description_clarity + comment_type are unified into 1 JSON call;
# project_type is cached per repo_name — ~1 call per record is a reasonable average.
_LLM_CALLS_PER_RECORD: int = 1


def run_pipeline(
    records: PRCommentStream,
    *,
    limit: Optional[int] = 100,
    stages: tuple[Callable, ...] | None = None,
    cache_key: Optional[str] = None,
    project_type: Optional[str] = None,
    contribution_nature: Optional[str] = None,
    clarity: Optional[str] = None,
    apply_filter: bool = True,
    min_body_length: int = 0,
    model_id: Optional[str] = None,
    provider_id: str = "groq",
) -> AnalysisReport:
    """Runs the full analysis pipeline and returns a consolidated report.

    When cache_key is provided, a cached report is returned on hit and the
    freshly computed report is persisted on miss.

    Args:
        records (PRCommentStream): raw stream of PRCommentRecord from ingestion.
        limit (Optional[int]): maximum number of records to consume. None processes all records. Default: 100.
        stages (tuple[Callable, ...] | None): pipeline stages applied in order.
            Defaults to (clean_stage, enrich_stage).
        cache_key (Optional[str]): SHA-256 hex digest of the dataset. When provided,
            the result is read from / written to cache/analyzes/.
        project_type (Optional[str]): keep only records with this project type.
        contribution_nature (Optional[str]): keep only records with this nature.
        clarity (Optional[str]): keep only records with this clarity level.
        apply_filter (bool): when False, skips enrich_filter_stage. Default: True.
        min_body_length (int): drop records whose body length is below this value
            before LLM enrichment, saving classification calls. 0 keeps all. Default: 0.
        model_id (Optional[str]): Groq model to use for classification. None keeps
            the currently active model.
        provider_id (str): LLM provider for classification, e.g. 'groq' or 'google'.
            Only applied when model_id is set. Default: 'groq'.

    Returns:
        AnalysisReport: consolidated report with all aggregated metrics.
    """
    if model_id is not None:
        set_model(model_id=model_id, provider_id=provider_id)

    if cache_key is not None:
        cached = load_report(key=cache_key, cache_dir=_REPORT_CACHE_DIR)
        if cached is not None:
            return cached

    estimated_calls = limit * _LLM_CALLS_PER_RECORD if limit is not None else 0
    reset_llm_counter(total=estimated_calls)
    if stages is not None:
        _stages = stages
    elif min_body_length > 0:
        length_filter = partial(filter_stage, min_body_length=min_body_length)
        _stages = (clean_stage, length_filter, enrich_stage)
    else:
        _stages = (clean_stage, enrich_stage)
    stream = reduce(lambda accumulated, stage: stage(records=accumulated), _stages, itertools.islice(records, limit))
    filtered = (
        enrich_filter_stage(
            records=stream,
            project_type=project_type,
            contribution_nature=contribution_nature,
            clarity=clarity,
        )
        if apply_filter
        else stream
    )
    report = compute_report(records=filtered)

    if cache_key is not None:
        save_report(key=cache_key, report=report, cache_dir=_REPORT_CACHE_DIR)

    return report
