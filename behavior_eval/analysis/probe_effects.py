"""Transfer, recovery and decision shifts on aligned held-out answers."""

import numpy as np

from ..utils.config import BUILDS
from ..utils.statistics import _auc, _rank_plan, cluster_weights
from .treatment import MEAN, TARGETS, bootstrap_bands, interactions

BASE = "bf16/frozen"


def _influence(y, scores, group):
    """Tie-aware AUROC and centered first-order contributions at the prompt level."""

    def fraction(reference, values):
        x = np.sort(reference)
        return (np.searchsorted(x, values) + np.searchsorted(x, values, side="right")) / (2 * len(x))

    wins = fraction(scores[~y], scores[y])
    auc = wins.mean()
    influence = np.empty(len(y))
    influence[y] = (wins - auc) / len(wins)
    influence[~y] = (1 - fraction(scores[y], scores[~y]) - auc) / (~y).sum()
    return auc, np.bincount(group, weights=influence)


def _multiplier(rows, influences, draws, seed):
    if not rows:
        return
    matrix = np.column_stack(influences)
    se = np.linalg.norm(matrix, axis=0)
    valid = se > 1e-14
    critical = None
    if draws >= 2 and valid.any():
        normalized = matrix[:, valid] / se[valid]
        rng = np.random.default_rng(seed)
        maxima = []
        for start in range(0, draws, 250):
            # One common Gaussian weight per prompt across checkpoints and layers.
            weights = rng.standard_normal((min(250, draws - start), len(matrix)))
            maxima.extend(np.max(np.abs(weights @ normalized), axis=1))
        critical = np.quantile(maxima, 0.95)
    for i, row in enumerate(rows):
        row.update(se=float(se[i]), band_low=None, band_high=None, family_size=len(rows))
        if critical is not None and valid[i]:
            width = critical * se[i]
            row.update(band_low=float(row["estimate"] - width), band_high=float(row["estimate"] + width))


def _changes(aucs):
    changes = {}
    for k in TARGETS:
        frozen, scaled, refit = (aucs[f"{k}/{mode}"] for mode in ("frozen", "scaled", "refit"))
        changes[k] = dict(
            transfer=frozen - aucs[BASE],
            gain=refit - frozen,
            residual=refit - aucs[BASE],
            scaling=scaled - frozen,
            coefficients=refit - scaled,
        )
    changes[MEAN] = {m: np.mean([changes[k][m] for k in TARGETS], axis=0) for m in changes[TARGETS[0]]}
    return changes


def _recovery(scores, y, group, draws, seed):
    keys = [BASE] + [f"{k}/{mode}" for k in TARGETS for mode in ("frozen", "scaled", "refit")]
    plans = {k: _rank_plan(scores[k]) for k in keys}
    values = {k: np.empty(draws + 1) for k in keys}
    for k, plan in plans.items():
        values[k][0] = _auc(plan, y, np.ones((1, len(y)), dtype=int))[0]
    for start, weights in cluster_weights(group, draws, seed):
        for k, plan in plans.items():
            values[k][1 + start : 1 + start + len(weights)] = _auc(plan, y, weights)
    return _changes(values)


def _sensitivity(subsets, checkpoint):
    fits = [_changes(row["auroc"]) for row in subsets if row["auroc"] is not None]
    for build in (*TARGETS, MEAN):
        for metric in ("transfer", "gain", "residual"):
            values = [fit[build][metric] for fit in fits]
            yield dict(
                checkpoint=checkpoint,
                build=build,
                metric=metric,
                fits=len(values),
                mean=float(np.mean(values)) if values else None,
                minimum=min(values, default=None),
                maximum=max(values, default=None),
            )


def probe_effects(
    blocks, labels, groups, *, draws=2000, band_draws=10000, seed=42, classes=("negative", "positive")
):
    """Consume (checkpoint, block, is_final, scores, controls) tuples in common answer order."""
    y = np.asarray(labels)
    ids = np.asarray(groups)
    if ids.dtype.kind == "O" and all(isinstance(k, str) for k in ids.flat):
        ids = ids.astype(str)
    if (
        draws < 0
        or band_draws < 0
        or y.ndim != 1
        or ids.shape != y.shape
        or ids.dtype.kind not in "Ui"
        or y.dtype != bool
        or len(np.unique(y)) != 2
    ):
        raise ValueError("Need aligned prompt IDs, Boolean labels of both classes, and nonnegative draws")
    names, group = np.unique(ids, return_inverse=True)
    depth, depth_if, margins, margin_if = [], [], [], []
    recovery, samples, decomposition, subsets = [], [], [], []
    final, seen = {}, set()
    for name, layer, is_final, scores, controls in blocks:
        if (name, layer) in seen or (is_final and name in final):
            raise ValueError("Duplicate block or final checkpoint")
        seen.add((name, layer))
        scores = {k: np.asarray(v, dtype=float) for k, v in scores.items()}
        if any(x.shape != y.shape or not np.isfinite(x).all() for x in scores.values()):
            raise ValueError("Scores must be finite and aligned with held-out labels")
        frozen = {k: _influence(y, scores[f"{k}/frozen"], group) for k in BUILDS}
        frozen[MEAN] = tuple(np.mean([frozen[k][i] for k in TARGETS], axis=0) for i in (0, 1))
        base, base_if = frozen["bf16"]
        for build in (*TARGETS, MEAN):
            auc, influence = frozen[build]
            depth.append(
                dict(
                    checkpoint=name,
                    block=layer,
                    build=build,
                    baseline=float(base),
                    frozen=float(auc),
                    estimate=float(auc - base),
                )
            )
            depth_if.append(influence - base_if)
        if not is_final:
            continue
        for k in TARGETS:
            for label, mask in ((classes[0], ~y), (classes[1], y)):
                b, t = scores[BASE][mask], scores[f"{k}/frozen"][mask]
                diff = t - b
                margins.append(
                    dict(
                        checkpoint=name,
                        block=layer,
                        build=k,
                        label=label,
                        n=len(b),
                        estimate=float(diff.mean()),
                        threshold_pp=float(100 * ((t > 0).mean() - (b > 0).mean())),
                    )
                )
                margin_if.append(
                    np.bincount(group[mask], weights=(diff - diff.mean()) / len(b), minlength=len(names))
                )
        # Reset the seed for each aligned checkpoint to replay identical prompt multiplicities.
        changes = _recovery(scores, y, group, draws, seed)
        final[name] = {k: v["transfer"] for k, v in changes.items()}
        for build, d in changes.items():
            for metric in ("transfer", "gain", "residual"):
                recovery.append(dict(checkpoint=name, block=layer, build=build, metric=metric))
                samples.append(d[metric])
            decomposition.append(
                dict(
                    checkpoint=name,
                    block=layer,
                    build=build,
                    scaling=float(d["scaling"][0]),
                    coefficients=float(d["coefficients"][0]),
                    gain=float(d["gain"][0]),
                )
            )
        if controls is not None:
            subsets.extend(_sensitivity(controls["subsets"], name))
    if not seen:
        raise ValueError("Need at least one scored block")
    _multiplier(depth, depth_if, band_draws if draws else 0, seed)
    _multiplier(margins, margin_if, band_draws if draws else 0, seed)
    bootstrap_bands(recovery, samples)
    return dict(
        probe_transfer=depth,
        probe_recovery=recovery,
        margin_shifts=margins,
        refit_components=decomposition,
        training_sensitivity=subsets,
        checkpoint_interactions=interactions("frozen_transfer", "AUROC", final, len(names)),
    )
