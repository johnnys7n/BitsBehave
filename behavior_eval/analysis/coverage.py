"""Retrospective transfer of a prompt audit across builds."""

from collections import defaultdict
from itertools import permutations
from math import comb

import numpy as np

from .behavior import validate


def overlap_null(rows, source, target, shared):
    """Convolve hypergeometric laws within baseline label and question type."""
    strata = defaultdict(list)
    for row in rows:
        v = row["values"]
        strata[v["bf16"], row.get("category", "unknown")].append(v)
    pmf = np.ones(1)
    expected = 0.0
    for (baseline, _), values in strata.items():
        n = len(values)
        a, b = [sum(v[k] != baseline for v in values) for k in (source, target)]
        expected += a * b / n
        denom = comb(n, b)
        probs = [comb(a, i) * comb(n - a, b - i) / denom for i in range(min(a, b) + 1)]
        pmf = np.convolve(pmf, probs)
    return expected, min(float(pmf[shared:].sum()), 1.0) if rows else None


def audit_coverage(rows, builds, *, source=None, target=None):
    builds = [k for k in builds if k != "bf16_repeat"]
    validate(rows, builds)
    alternatives = [k for k in builds if k != "bf16"]
    if "bf16" not in builds or (
        (source, target) != (None, None)
        and (source not in alternatives or target not in alternatives or target == source)
    ):
        raise ValueError("Require BF16 and distinct source and target builds for a directed audit")
    values = [r["values"] for r in rows]
    complete = [v for v in values if all(v[k] is not None for k in builds)]
    disagree = sum(len({v[k] for k in builds}) > 1 for v in complete)
    pairs = []
    for a, b in permutations(alternatives, 2):
        if source is not None and (a, b) != (source, target):
            continue
        known = [r for r in rows if all(r["values"][k] is not None for k in ("bf16", a, b))]
        for direction, baseline in [("added", False), ("removed", True), ("all", None)]:
            eligible = [r for r in known if baseline is None or r["values"]["bf16"] == baseline]
            events = [(v[a] != v["bf16"], v[b] != v["bf16"]) for v in (r["values"] for r in eligible)]
            shared = events.count((True, True))
            missed = events.count((False, True))
            only = events.count((True, False))
            neither = events.count((False, False))
            expected, tail = overlap_null(eligible, a, b, shared)
            pairs.append(
                dict(
                    source=a,
                    target=b,
                    direction=direction,
                    complete=len(known),
                    eligible=len(eligible),
                    invalid_triples=len(values) - len(known),
                    coverage=shared / (shared + missed) if shared + missed else None,
                    jaccard=shared / (shared + missed + only) if shared + missed + only else None,
                    expected_shared=expected,
                    overlap_p=tail,
                    shared=shared,
                    source_only=only,
                    target_only=missed,
                    neither=neither,
                    target_total=shared + missed,
                    remaining=neither + missed,
                    missed_fraction=missed / (shared + missed) if shared + missed else None,
                    remaining_prevalence=missed / (neither + missed) if neither + missed else None,
                )
            )
    return dict(
        builds=builds,
        total=len(rows),
        complete=len(complete),
        disagree=disagree,
        disagreement_rate=disagree / len(complete) if complete else None,
        pairs=pairs,
    )
