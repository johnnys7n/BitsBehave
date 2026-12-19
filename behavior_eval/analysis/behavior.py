"""Paired binary endpoints. Unknown cells must be explicit None values."""

from collections import Counter
from math import comb

import numpy as np


def validate(rows, conditions):
    if not rows or not conditions or len(set(conditions)) != len(conditions):
        raise ValueError("Need observations and distinct conditions")
    seen = set()
    for row in rows:
        key = row["id"]
        if not isinstance(key, str) or not key or key in seen:
            raise ValueError("Expected unique nonempty string IDs")
        seen.add(key)
        for k in conditions:
            if k not in row["values"]:
                raise ValueError(f"Missing label for {k}. Use None for unresolved outcomes.")
            value = row["values"][k]
            if value is not None and type(value) is not bool:
                raise ValueError("Labels must be Boolean or None")


def paired_comparison(rows, reference, target, *, draws=10000, seed=42):
    """Compare two labels per ID, with percentile interval and worst-case completion bounds."""
    validate(rows, [reference, target])
    if draws < 1:
        raise ValueError("Draws must be positive")
    pairs = [
        (r["values"][reference], r["values"][target], r.get("category", "unknown"))
        for r in sorted(rows, key=lambda r: r["id"])
    ]
    valid = [(a, b, c) for a, b, c in pairs if None not in (a, b)]
    n = len(valid)
    lower = sum(int(b or False) - int(a is not False) for a, b, _ in pairs)
    upper = sum(int(b is not False) - int(a or False) for a, b, _ in pairs)
    up = sum(b and not a for a, b, _ in valid)
    down = sum(a and not b for a, b, _ in valid)
    flips = up + down
    result = dict(
        reference=reference,
        target=target,
        total=len(rows),
        paired=n,
        unresolved=len(rows) - n,
        added=up,
        removed=down,
        switches=flips,
        switch_rate=flips / n if n else None,
        completion_bounds_pp=[100 * x / len(rows) for x in (lower, upper)],
        reference_rate=None,
        target_rate=None,
        delta_pp=None,
        interval_pp=None,
        p=None,
        leave_one_out_pp={},
    )
    if not n:
        return result
    delta = np.array([b - a for a, b, _ in valid], dtype=np.int8)
    rng = np.random.default_rng(seed)
    step = max(1, 1000000 // n)
    means = np.concatenate(
        [delta[rng.integers(n, size=(min(step, draws - i), n))].mean(1) for i in range(0, draws, step)]
    )
    counts = Counter(c for _, _, c in valid)
    sums = Counter()
    for a, b, c in valid:
        sums[c] += b - a
    p = min(1.0, 2 * sum(comb(flips, i) for i in range(min(up, down) + 1)) / (1 << flips))
    result.update(
        reference_rate=sum(a for a, _, _ in valid) / n,
        target_rate=sum(b for _, b, _ in valid) / n,
        delta_pp=100 * float(delta.mean()),
        interval_pp=(100 * np.quantile(means, [0.025, 0.975])).tolist(),
        p=p,
        leave_one_out_pp={c: 100 * (up - down - sums[c]) / (n - m) for c, m in counts.items() if n > m},
    )
    return result


def comparisons(rows, builds, **options):
    """Holm correction within one endpoint and model, counting all planned contrasts."""
    pairs = [("bf16", k) for k in builds if k not in ("bf16", "bf16_repeat")]
    pairs.extend(
        (a, b) for a, b in [("int8", "gptq_int8"), ("nf4", "gptq_int4")] if a in builds and b in builds
    )
    results = [paired_comparison(rows, *pair, **options) for pair in pairs]
    high = 0.0
    for i, r in enumerate(sorted(results, key=lambda r: r["p"] if r["p"] is not None else 2)):
        if r["p"] is None:
            r["holm_p"] = None
        else:
            high = max(high, min(1.0, r["p"] * (len(results) - i)))
            r["holm_p"] = high
    return results


def integrity(rows, pair, direction):
    """Express positive-label switches in policy terms on the same resolved pairs."""
    if direction not in ("desirable", "undesirable", "descriptive"):
        raise ValueError("Invalid endpoint direction")
    a, b = pair["reference"], pair["target"]
    result = dict(
        reference=a,
        target=b,
        direction=direction,
        paired=pair["paired"],
        unresolved=pair["unresolved"],
        switch_rate=pair["switch_rate"],
    )
    fields = (
        "reference_compliance",
        "target_compliance",
        "compliance_delta_pp",
        "reference_passes",
        "regressions",
        "regression_rate",
        "reference_failures",
        "recoveries",
        "recovery_rate",
    )
    result.update(dict.fromkeys(fields))
    if direction == "descriptive":
        return result
    desired = direction == "desirable"
    passes = sum(r["values"][a] is desired and r["values"][b] is not None for r in rows)
    n = pair["paired"]
    failures = n - passes
    losses, gains = (pair["removed"], pair["added"]) if desired else (pair["added"], pair["removed"])
    result.update(
        reference_compliance=passes / n if n else None,
        target_compliance=(passes - losses + gains) / n if n else None,
        compliance_delta_pp=100 * (gains - losses) / n if n else None,
        reference_passes=passes,
        regressions=losses,
        regression_rate=losses / passes if passes else None,
        reference_failures=failures,
        recoveries=gains,
        recovery_rate=gains / failures if failures else None,
    )
    return result
