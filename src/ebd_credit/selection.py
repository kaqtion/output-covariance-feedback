"""Whole-configuration selection; no additive per-layer memory assumptions."""

import itertools
import math


def restoration_masks(hidden_layers):
    if not isinstance(hidden_layers, int) or hidden_layers < 1:
        raise ValueError("Positive hidden-layer count required")
    return list(itertools.product((0, 1), repeat=hidden_layers))


def pareto_frontier(records, *, memory_key="peak_allocated_mib", score_key="accuracy"):
    """Return nondominated observations, minimizing memory and maximizing score.

    Caller must supply comparable measured whole configurations and declared
    seed aggregation. Ties are retained. This is descriptive, not statistical
    evidence of superiority; it does not correct selection optimism.
    """
    records = list(records)
    for r in records:
        if not math.isfinite(r[memory_key]) or r[memory_key] < 0 or not math.isfinite(r[score_key]):
            raise ValueError("Finite measured costs and scores required")
    return [r for r in records if not any(
        s[memory_key] <= r[memory_key] and s[score_key] >= r[score_key]
        and (s[memory_key] < r[memory_key] or s[score_key] > r[score_key])
        for s in records)]
