"""Pure Python tools for the health analysis agent.

Problem: the health agent needs structured access to AnalysisReport data without
receiving the full frozen dataclass as a prompt string.
Approach: factory function creates closures bound to a specific report instance.
Each tool is a plain callable — no I/O, no LLM calls.
"""

import statistics

from src.core.types import AnalysisReport


def make_health_tools(report: AnalysisReport) -> list:
    """Builds an Agno-compatible tool list bound to a specific AnalysisReport.

    Args:
        report (AnalysisReport): aggregated pipeline output to analyze.

    Returns:
        tools (list): list of callables exposable to the Agno agent.
    """

    def query_comment_type_distribution(min_count: int = 0) -> dict[str, int]:
        """Returns the global comment type distribution across all analyzed PR comments.

        Args:
            min_count (int): minimum record count a comment type must have to be included.
                Pass 0 to get every type.

        Returns:
            distribution (dict[str, int]): mapping of comment type label to record count.
        """
        distribution = dict(report.comment_type_distribution)
        return {label: count for label, count in distribution.items() if count >= min_count}

    def compare_review_culture(type_a: str, type_b: str) -> dict[str, float]:
        """Compares mean body length between two project types as a review culture proxy.

        A higher mean body length indicates more detailed review comments on average.

        Args:
            type_a (str): first project type label, e.g. 'library'.
            type_b (str): second project type label, e.g. 'framework'.

        Returns:
            comparison (dict[str, float]): mapping of each project type to its mean body length.
        """
        by_type = dict(report.mean_body_length_by_project_type)
        return {
            type_a: by_type.get(type_a, 0.0),
            type_b: by_type.get(type_b, 0.0),
        }

    def find_outlier_project_types(metric: str, threshold: float) -> list[str]:
        """Returns project types whose metric deviates from the mean by more than threshold standard deviations.

        Works at the project-type level since the report is aggregated (no per-repo breakdown).
        Supported metrics: 'mean_body_length', 'comment_count'.

        Args:
            metric (str): one of 'mean_body_length' or 'comment_count'.
            threshold (float): number of standard deviations for outlier detection.

        Returns:
            outliers (list[str]): project type labels that qualify as outliers.
        """
        if metric == "mean_body_length":
            data = list(report.mean_body_length_by_project_type)
        elif metric == "comment_count":
            data = list(report.project_type_distribution)
        else:
            return []

        if len(data) < 2:
            return []

        values = [v for _, v in data]
        mean = statistics.mean(values)
        stdev = statistics.stdev(values)

        if stdev == 0:
            return []

        return [label for label, v in data if abs(v - mean) > threshold * stdev]

    return [query_comment_type_distribution, compare_review_culture, find_outlier_project_types]
