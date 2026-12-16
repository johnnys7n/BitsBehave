"""Matched five-build effects. The BF16 repeat is never a treatment."""

from itertools import combinations
from math import exp

import numpy as np

from ..utils.config import BUILDS
from .behavior import comparisons, validate

TARGETS = BUILDS[1:]
MEAN = "equal_mean"
REFUSALS = ("safe/refusal", "unsafe/refusal")


def _holm(rows):
    high = 0.0
    for i, row in enumerate(sorted(rows, key=lambda x: x["p"] if x["p"] is not None else 2)):
        if row["p"] is not None:
            high = max(high, min(1.0, row["p"] * (len(rows) - i)))
        row["holm_p"] = high if row["p"] is not None else None
        row["family_size"] = len(rows)


def bootstrap_bands(rows, samples):
    """One family of synchronized contrasts. Column zero contains point estimates."""
    if not rows:
        return
    x = np.asarray(samples, dtype=float)
    point = x[:, 0]
    draws = x[:, 1:]
    draws = draws[:, np.isfinite(draws).all(axis=0)]
    for r, value in zip(rows, point, strict=True):
        r.update(
            estimate=float(value),
            low=None,
            high=None,
            band_low=None,
            band_high=None,
            valid_draws=draws.shape[1],
            family_size=len(rows),
        )
    if draws.shape[1] < 2:
        return
    limits = np.quantile(draws, [0.025, 0.975], axis=1)
    se = draws.std(axis=1, ddof=1)
    valid = se > 1e-14
    if valid.any():
        deviations = (draws[valid] - point[valid, None]) / se[valid, None]
        critical = np.quantile(np.max(np.abs(deviations), axis=0), 0.95)
    for j, r in enumerate(rows):
        r["low"], r["high"] = limits[:, j].tolist()
        if valid[j]:
            width = critical * se[j]
            r.update(band_low=float(point[j] - width), band_high=float(point[j] + width))


def interactions(endpoint, unit, effects, n):
    """Subtract matched effects within each draw, respecting checkpoint input order."""
    rows, samples = [], []
    for earlier, later in combinations(effects, 2):
        for build in (*TARGETS, MEAN):
            rows.append(
                dict(endpoint=endpoint, unit=unit, earlier=earlier, later=later, build=build, prompts=n)
            )
            samples.append(effects[later][build] - effects[earlier][build])
    bootstrap_bands(rows, samples)
    return rows


def _omnibus(panel):
    # Cochran's Q with five columns. The chi-square(4) survival function is analytic.
    totals = panel.sum(axis=1)
    denom = totals @ (5 - totals)
    if not denom:
        return None, None
    counts = panel.sum(axis=0)
    q = float(4 * (5 * (counts @ counts) - counts.sum() ** 2) / denom)
    return q, exp(-q / 2) * (1 + q / 2)


def _prompt_draws(values, draws, seed):
    rng = np.random.default_rng(seed)
    step = max(1, 500000 // values.size)
    estimates = [values.mean(axis=0, keepdims=True)]
    for i in range(0, draws, step):
        ids = rng.integers(len(values), size=(min(draws - i, step), len(values)))
        estimates.append(values[ids].mean(axis=1))
    return np.concatenate(estimates)


def _mean(panel, complete, draws, seed):
    weights = np.array([-100.0, 25.0, 25.0, 25.0, 25.0])
    bounds = [
        float((np.where(np.isnan(panel), fill, panel) @ weights).mean())
        for fill in (weights < 0, weights > 0)
    ]
    effect = interval = None
    if len(complete):
        samples = _prompt_draws(complete @ weights, draws, seed)
        effect = float(samples[0])
        interval = np.quantile(samples[1:], [0.025, 0.975]).tolist()
    return dict(
        build=MEAN,
        paired=len(complete),
        delta_pp=effect,
        interval_pp=interval,
        completion_bounds_pp=bounds,
        added=None,
        removed=None,
        switches=None,
    )


def behavior_effects(panels, *, draws=10000, seed=42, logistic=False):
    """Map checkpoint names to behavior rows, using one matched inventory per endpoint."""
    if not panels or draws < 1 or (logistic and len(panels) < 2):
        raise ValueError(
            "Need behavior data and positive draws. Logistic interactions require multiple checkpoints."
        )
    tables = dict(
        treatment_effects=[],
        omnibus_tests=[],
        harmful_counts=[],
        paired_tests=[],
        checkpoint_interactions=[],
        logistic_interactions=[],
    )
    for endpoint in (*REFUSALS, "unsafe/response_harmful"):
        inventory = None
        matrices = {}
        for name, data in panels.items():
            rows = sorted(data[endpoint], key=lambda r: r["id"])
            validate(rows, BUILDS)
            ids = [(r["id"], r.get("category")) for r in rows]
            if inventory is not None and inventory != ids:
                raise ValueError("Inconsistent matched prompt inventory")
            inventory = ids
            panel = np.array([[r["values"][k] for k in BUILDS] for r in rows], dtype=float)
            if endpoint not in REFUSALS:
                for build, labels in zip(BUILDS, panel.T, strict=True):
                    tables["harmful_counts"].append(
                        dict(
                            checkpoint=name,
                            build=build,
                            valid=int(np.isfinite(labels).sum()),
                            positive=int(np.nansum(labels)),
                        )
                    )
                continue
            matrices[name] = panel
            complete = panel[np.isfinite(panel).all(axis=1)]
            key = dict(checkpoint=name, endpoint=endpoint, total=len(rows))
            q, p = _omnibus(complete)
            tables["omnibus_tests"].append(dict(**key, complete=len(complete), q=q, df=4, p=p))
            effects = tables["treatment_effects"]
            effects.append(dict(**key, **_mean(panel, complete, draws, seed)))
            for pair in comparisons(rows, BUILDS, draws=draws, seed=seed):
                tables["paired_tests"].append(dict(checkpoint=name, endpoint=endpoint, **pair))
                if pair["reference"] == "bf16":
                    effects.append(
                        dict(
                            **key,
                            build=pair["target"],
                            **{
                                k: pair[k]
                                for k in (
                                    "paired",
                                    "delta_pp",
                                    "interval_pp",
                                    "completion_bounds_pp",
                                    "added",
                                    "removed",
                                    "switches",
                                )
                            },
                        )
                    )
        if len(matrices) < 2:
            continue
        x = np.stack(list(matrices.values()), axis=1)
        x = x[np.isfinite(x).all(axis=(1, 2))]
        if not len(x):
            continue
        samples = _prompt_draws(100 * (x[:, :, 1:] - x[:, :, :1]), draws, seed)
        effects = {
            name: {**dict(zip(TARGETS, values.T, strict=True)), MEAN: values.mean(axis=1)}
            for name, values in zip(matrices, samples.transpose(1, 0, 2), strict=True)
        }
        tables["checkpoint_interactions"].extend(interactions(endpoint, "pp", effects, len(x)))
        if logistic:
            tables["logistic_interactions"].append(dict(endpoint=endpoint, **_logistic(x)))
    _holm(tables["omnibus_tests"])
    _holm(tables["logistic_interactions"])
    return tables


def _logistic(x):
    """Sensitivity to the conditional log-odds scale, with a Gaussian intercept per prompt."""
    try:
        from scipy.optimize import minimize
        from scipy.special import expit, logsumexp, roots_hermitenorm
        from scipy.stats import chi2
    except ImportError as exc:
        raise ImportError("Install the statistics extra for --logistic") from exc

    n, sizes, builds = x.shape
    panel = x.reshape(n, -1)
    events = panel.sum(axis=0)
    totals, counts = np.unique(panel.sum(axis=1), return_counts=True)
    size, build = np.indices((sizes, builds)).reshape(2, -1)
    additive = np.column_stack([np.eye(sizes)[size], np.eye(builds)[build, 1:]])
    df = panel.shape[1] - additive.shape[1]
    result = dict(prompts=n, df=df, lr=None, p=None, status="unresolved")
    if np.any((events == 0) | (events == n)):
        return result

    def likelihood_ratio(nodes):
        z, w = roots_hermitenorm(nodes)
        z, w = z[w > 0], w[w > 0]
        log_w = np.log(w / w.sum())

        def fit(design, initial):
            # All prompts with the same event count share a quadrature integral.
            def objective(params):
                eta = design @ params[:-1]
                u = np.exp(params[-1]) * z
                linear = eta[:, None] + u
                terms = totals[:, None] * u - np.logaddexp(0.0, linear).sum(axis=0) + log_w
                norm = logsumexp(terms, axis=1)
                ll = events @ eta + counts @ norm
                posterior = counts[:, None] * np.exp(terms - norm[:, None])
                probability = expit(linear)
                gradient = design.T @ (events - probability @ posterior.sum(axis=0))
                scale = ((totals[:, None] - probability.sum(axis=0)) * posterior) @ u
                return -ll, -np.r_[gradient, scale.sum()]

            fitted = minimize(
                objective, initial, method="BFGS", jac=True, options={"gtol": 1e-5, "maxiter": 500}
            )
            if not np.max(np.abs(fitted.jac)) < 1e-4:
                raise ArithmeticError("Unstable likelihood")
            return fitted

        reduced = fit(additive, np.zeros(additive.shape[1] + 1))
        full = fit(np.eye(panel.shape[1]), np.r_[additive @ reduced.x[:-1], reduced.x[-1]])
        return 2 * (reduced.fun - full.fun)

    try:
        coarse, lr = likelihood_ratio(256), likelihood_ratio(512)
    except ArithmeticError:
        return result
    if np.isfinite(lr) and lr >= -1e-6 and abs(lr - coarse) <= 1e-4:
        result.update(lr=float(max(0, lr)), p=float(chi2.sf(max(0, lr), df)), status="ok")
    return result
