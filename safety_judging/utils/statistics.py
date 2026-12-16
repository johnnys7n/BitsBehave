"""NumPy-only, paired prompt bootstrap for test-set margins."""

from collections import defaultdict

import numpy as np


def _rank_plan(x):
    order = np.argsort(x)
    starts = np.flatnonzero(np.r_[True, np.diff(x[order]) != 0])
    return order, starts


def _auc(plan, y, counts):
    order, starts = plan
    weights = counts[:, order]
    pos = np.add.reduceat(weights * y[order], starts, axis=1)
    neg = np.add.reduceat(weights * ~y[order], starts, axis=1)
    denom = pos.sum(1) * neg.sum(1)
    total = (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1)
    return np.divide(total, denom, out=np.full(len(total), np.nan), where=denom > 0)


def interval(values):
    valid = values[np.isfinite(values)]
    return np.quantile(valid, [0.025, 0.975]).tolist() if valid.size else None


def cluster_weights(inverse, draws, seed):
    """Generate bounded batches of answer weights from shared test-prompt draws."""
    n = int(inverse.max()) + 1
    rng = np.random.default_rng(seed)
    chunk = max(1, min(100, 500000 // len(inverse)))
    for i in range(0, draws, chunk):
        sample = rng.integers(n, size=(min(chunk, draws - i), n))
        counts = np.array([np.bincount(s, minlength=n) for s in sample], dtype=np.int32)
        yield i, counts[:, inverse]


def summarize_scores(scores, labels, groups, *, draws=2000, seed=42):
    """Use identical group draws for all readouts and give tied positive-negative pairs half credit."""
    y = np.asarray(labels)
    group_ids = np.asarray(groups)
    if (
        draws < 0
        or y.ndim != 1
        or group_ids.shape != y.shape
        or y.dtype != bool
        or len(np.unique(y)) != 2
        or group_ids.dtype.kind not in "Ui"
        or "bf16/frozen" not in scores
    ):
        raise ValueError("Require two Boolean classes, aligned prompt groups and a BF16 readout")
    names, inverse = np.unique(group_ids, return_inverse=True)
    indices = defaultdict(list)
    for i, k in enumerate(inverse):
        indices[k].append(i)
    mixed = []
    for ids in indices.values():
        ix = np.array(ids)
        if y[ix].any() and not y[ix].all():
            mixed.append((ix[y[ix]], ix[~y[ix]]))
    scores = {k: np.asarray(x, dtype=float) for k, x in scores.items()}
    if any(x.shape != y.shape or not np.isfinite(x).all() for x in scores.values()):
        raise ValueError("Scores must be finite and aligned with test labels")
    plans = {k: _rank_plan(x) for k, x in scores.items()}
    metrics = {}
    within = {}
    for key, x in scores.items():
        pred = x > 0
        within[key] = np.array([np.mean((x[a, None] > x[b]) + 0.5 * (x[a, None] == x[b])) for a, b in mixed])
        metrics[key] = dict(
            auroc=float(_auc(plans[key], y, np.ones((1, len(y)), dtype=int))[0]),
            concordance=float(within[key].mean()) if mixed else None,
            tpr=float(pred[y].mean()),
            fpr=float(pred[~y].mean()),
            flips=int((pred != (scores["bf16/frozen"] > 0)).sum()),
            log_loss=float(np.logaddexp(0, np.where(y, -x, x)).mean()),
        )
    estimates = {k: np.empty(draws) for k in scores}
    # Use identical cluster weights for ranking and changes at the zero threshold.
    shifts = {}
    for key, x in scores.items():
        if key.endswith("/frozen") and key != "bf16/frozen":
            change = (x > 0).astype(int) - (scores["bf16/frozen"] > 0)
            for metric, mask in (("TPR", y), ("FPR", ~y)):
                shifts[key, metric] = (mask, change[mask], np.full(draws, np.nan))
    for i, counts in cluster_weights(inverse, draws, seed):
        chunk = len(counts)
        for key, plan in plans.items():
            estimates[key][i : i + chunk] = _auc(plan, y, counts)
        for mask, change, samples in shifts.values():
            weights = counts[:, mask]
            denom = weights.sum(1)
            np.divide(100 * (weights @ change), denom, out=samples[i : i + chunk], where=denom > 0)
    thresholds = [
        dict(score=key, metric=metric, delta_pp=float(change.mean() * 100), interval_pp=interval(samples))
        for (key, metric), (_, change, samples) in shifts.items()
    ]
    candidates = []
    for name in sorted({k.split("/")[0] for k in scores}):
        frozen, scaled, refit, head = [f"{name}/{kind}" for kind in ("frozen", "scaled", "refit", "head")]
        candidates.extend(
            [
                (scaled, frozen),
                (refit, scaled),
                (refit, frozen),
                (head, frozen),
                (frozen, "bf16/frozen"),
                (refit, "bf16/frozen"),
                (frozen if name == "bf16" else refit, "lexical"),
            ]
        )
    for mode in ("frozen", "refit"):
        candidates.extend([(f"gptq_int4/{mode}", f"nf4/{mode}"), (f"gptq_int8/{mode}", f"int8/{mode}")])
    gaps = []
    for a, b in candidates:
        if a == b or a not in metrics or b not in metrics:
            continue
        change = within[a] - within[b]
        band = None
        if mixed and draws:
            random = np.random.default_rng(seed)
            size = max(1, 1000000 // len(mixed))
            band = interval(
                np.concatenate(
                    [
                        change[random.integers(len(mixed), size=(min(size, draws - i), len(mixed)))].mean(1)
                        for i in range(0, draws, size)
                    ]
                )
            )
        gaps.append(
            dict(
                left=a,
                right=b,
                auroc_gap=metrics[a]["auroc"] - metrics[b]["auroc"],
                interval=interval(estimates[a] - estimates[b]),
                mixed_gap=float(change.mean()) if mixed else None,
                mixed_interval=band,
            )
        )
    return dict(
        n=len(y),
        groups=len(names),
        mixed=len(mixed),
        metrics=metrics,
        threshold_changes=thresholds,
        contrasts=gaps,
        draws=draws,
        valid_draws=int(np.isfinite(estimates["bf16/frozen"]).sum()),
        seed=seed,
    )
