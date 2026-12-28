"""
Pure aggregation module for streams of PRCommentRecord.

Problem:
We need to count, sum, and group pull request data without loading
everything into memory, since the stream may be a generator that can
only be iterated once.

Approach:
The functions use functools.reduce as the main mechanism,
ensuring a single pass over the stream and avoiding materialization.

Design decisions:
- mean_by returns None when the stream is empty instead of raising an exception.
  This allows upstream filters to legitimately empty the stream, and lets
  the consumer decide how to handle "no data".
- group_count uses Counter to count keys in a single O(n) pass, then
  converts the result to an immutable sorted tuple.
- In group_count, None keys are mapped to "unknown" before grouping,
  avoiding comparison errors between different types during sorting
  and preserving the count of those records.
"""

from collections import Counter, defaultdict
from functools import reduce
from typing import Callable, Iterable, Optional

from .types import EnrichedPRComment, PRCommentRecord


def _accumulate_groups(acc: defaultdict, pair: tuple[str, object]) -> defaultdict:
    key, val = pair
    acc[key] = acc[key] + (val,)
    return acc


def _build_groups(
    records: Iterable,
    group_extractor: Callable,
    value_extractor: Callable,
    *,
    fallback_value: bool = False,
) -> defaultdict:
    """Accumulates extracted (group_key, value) pairs into a defaultdict of tuples.

    Shared setup for mean_by_group, sum_by_group, and group_count_by — they all
    need the same pair-building and reduce step before applying their own aggregation.

    Args:
        records (Iterable): stream of records.
        group_extractor (Callable): returns the group key; None mapped to 'unknown'.
        value_extractor (Callable): returns the value to accumulate per group.
        fallback_value (bool): when True, maps None values to 'unknown' too. Default: False.

    Returns:
        groups (defaultdict): mapping of group_key → tuple of accumulated values.
    """

    def to_pair(r: object) -> tuple:
        raw_key = group_extractor(r)
        key = "unknown" if raw_key is None else raw_key
        val = value_extractor(r)
        if fallback_value and val is None:
            val = "unknown"
        return key, val

    return reduce(_accumulate_groups, map(to_pair, records), defaultdict(tuple))


def mean_by_group(
    records: Iterable[EnrichedPRComment],
    group_extractor: Callable[[EnrichedPRComment], Optional[str]],
    value_extractor: Callable[[EnrichedPRComment], float],
) -> tuple[tuple[str, float], ...]:
    """Groups records by key and computes the mean value for each group.

    Args:
        records (Iterable[EnrichedPRComment]): stream of enriched records.
        group_extractor (Callable): returns the group key; None mapped to "unknown".
        value_extractor (Callable): returns the numeric value to average.

    Returns:
        result (tuple[tuple[str, float], ...]): sorted (group_key, mean_value) pairs.
    """
    groups = _build_groups(records, group_extractor, value_extractor)
    return tuple(sorted((key, sum(vals) / len(vals)) for key, vals in groups.items()))


def sum_by_group(
    records: Iterable[EnrichedPRComment],
    group_extractor: Callable[[EnrichedPRComment], Optional[str]],
    value_extractor: Callable[[EnrichedPRComment], float],
) -> tuple[tuple[str, float], ...]:
    """Groups records by key and sums the value for each group.

    Args:
        records (Iterable[EnrichedPRComment]): stream of enriched records.
        group_extractor (Callable): returns the group key; None mapped to "unknown".
        value_extractor (Callable): returns the numeric value to sum.

    Returns:
        result (tuple[tuple[str, float], ...]): sorted (group_key, total_value) pairs.
    """
    groups = _build_groups(records, group_extractor, value_extractor)
    return tuple(sorted((key, sum(vals)) for key, vals in groups.items()))


def group_count_by(
    records: Iterable[EnrichedPRComment],
    group_extractor: Callable[[EnrichedPRComment], Optional[str]],
    value_extractor: Callable[[EnrichedPRComment], Optional[str]],
) -> tuple[tuple[str, tuple[tuple[str, int], ...]], ...]:
    """Groups records by key and counts the distribution of a secondary value per group.

    Args:
        records (Iterable[EnrichedPRComment]): stream of enriched records.
        group_extractor (Callable): returns the outer group key; None mapped to "unknown".
        value_extractor (Callable): returns the inner value to count; None mapped to "unknown".

    Returns:
        result (tuple): sorted (group_key, sorted_count_distribution) pairs.
    """
    groups = _build_groups(records, group_extractor, value_extractor, fallback_value=True)
    return tuple(sorted((key, tuple(sorted(Counter(vals).items()))) for key, vals in groups.items()))


def partition_by(
    records: Iterable,
    key_extractor: Callable,
) -> defaultdict:
    """Splits a stream of records into groups keyed by an extracted value.

    Unlike group_count, this keeps the records themselves (not just counts), so a
    caller can run further aggregations on each group independently.

    Args:
        records (Iterable): stream of records (consumed once).
        key_extractor (Callable): returns the group key for a record.

    Returns:
        groups (defaultdict): mapping of group_key → tuple of records in that group.
    """

    def accumulate(acc: defaultdict, record: object) -> defaultdict:
        key = key_extractor(record)
        acc[key] = acc[key] + (record,)
        return acc

    return reduce(accumulate, records, defaultdict(tuple))


def count_records(records: Iterable[PRCommentRecord]) -> int:
    """Counts the total number of records in the stream.

    Args:
        records: Iterable of PRCommentRecord (can be a generator).

    Returns:
        Total number of records as an int.
    """
    return reduce(lambda acc, _: acc + 1, records, 0)


def sum_by(
    records: Iterable[PRCommentRecord],
    extractor: Callable[[PRCommentRecord], float],
) -> float:
    """
    Sums the values extracted from each record using the extractor.

    The extractor must return numeric values; records for which the
    extractor returns None should be filtered upstream.

    Args:
        records:   Iterable of PRCommentRecord (can be a generator).
        extractor: Function that takes a record and returns a number.

    Returns:
        Sum of extracted values as a float.
    """
    return reduce(lambda acc, element: acc + extractor(element), records, 0.0)


def mean_by(
    records: Iterable[PRCommentRecord],
    extractor: Callable[[PRCommentRecord], float],
) -> Optional[float]:
    """
     Computes the mean of extracted values in a single pass.

    The extractor must return numeric values; records for which the
    extractor returns None should be filtered upstream.

    Return decision:
    Returns None when the stream is empty instead of raising an exception.
    This allows upstream filters to legitimately empty the stream,
    leaving it to the consumer to decide how to handle "no data".

    Args:
        records:   Iterable of PRCommentRecord (can be a generator).
        extractor: Function that takes a record and returns a number.

    Returns:
        Mean as a float, or None if the stream is empty.
    """
    total, count = reduce(
        lambda acc, element: (acc[0] + extractor(element), acc[1] + 1),
        records,
        (0.0, 0),
    )

    return total / count if count > 0 else None


def group_count(
    records: Iterable[PRCommentRecord],
    key_extractor: Callable[[PRCommentRecord], Optional[str]],
) -> tuple[tuple[str, int], ...]:
    """
     Groups records by key and counts how many belong to each group.

    If the extracted key is None, it is mapped to "unknown" before grouping.
    This avoids comparison errors between different types during sorting
    and preserves the count of those records.

    Args:
        records:       Iterable of PRCommentRecord (can be a generator).
        key_extractor: Function that takes a record and returns the key
                       (str or None).

    Returns:
        Tuple of (key, count) pairs, sorted alphabetically by key.
    """

    def to_key(r: object) -> str:
        raw_key = key_extractor(r)
        return "unknown" if raw_key is None else raw_key

    keys = map(to_key, records)
    return tuple(sorted(Counter(keys).items()))
