"""Summarize observed trial agreement and accepted objective reductions."""
from dataclasses import dataclass
from math import fsum


@dataclass(frozen=True)
class TraceSummary:
    accepted: int
    rejected: int
    clipped: int
    net_reduction: float
    agreement_range: tuple | None


def summarize(result):
    accepted = [step for step in result.trace if step.accepted]
    ratios = [step.ratio for step in result.trace if step.ratio is not None]
    return TraceSummary(len(accepted), len(result.trace) - len(accepted),
                        sum(step.clipped for step in result.trace), fsum(step.actual for step in accepted),
                        (min(ratios), max(ratios)) if ratios else None)
