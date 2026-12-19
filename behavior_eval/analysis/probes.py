"""Probe fitting with train-only preprocessing and reusable numeric test scores."""

import math
import random
import warnings
from collections import Counter, defaultdict

import numpy as np

from ..utils.statistics import summarize_scores


def fit(features, y, c=1.0):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression

    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        return LogisticRegression(C=c, solver="liblinear", random_state=42, max_iter=1000).fit(features, y)


def fit_scores(train, test, labels):
    from sklearn.preprocessing import StandardScaler

    y = np.asarray(labels)
    if (
        y.ndim != 1
        or y.dtype != bool
        or len(np.unique(y)) != 2
        or set(train) != set(test)
        or "bf16" not in train
    ):
        raise ValueError("Require two Boolean classes and matched train/test builds including BF16")
    shape = train["bf16"].shape
    test_shape = test["bf16"].shape
    if len(shape) != 2 or len(test_shape) != 2 or shape[0] != len(y) or shape[1] != test_shape[1]:
        raise ValueError("Incompatible feature dimensions")
    for arrays, expected in ((train, shape), (test, test_shape)):
        if any(x.shape != expected or not np.isfinite(x).all() for x in arrays.values()):
            raise ValueError("Mismatched or nonfinite features")
    base = StandardScaler().fit(train["bf16"])
    head = fit(base.transform(train["bf16"]), y)
    scores = {"bf16/frozen": head.decision_function(base.transform(test["bf16"]))}
    distances = {}
    for name, x in train.items():
        if name == "bf16":
            continue
        target = StandardScaler().fit(x)
        z = test[name]
        centered = target.transform(z)
        fixed = base.transform(z)
        frozen = head.decision_function(fixed)
        scores[name + "/frozen"] = frozen
        scores[name + "/center"] = frozen + (base.mean_ - target.mean_) @ (head.coef_[0] / base.scale_)
        scores[name + "/scaled"] = head.decision_function(centered)
        scores[name + "/refit"] = fit(target.transform(x), y).decision_function(centered)
        scores[name + "/head"] = fit(base.transform(x), y).decision_function(fixed)
        a, b = test["bf16"].astype(float), z.astype(float)
        denom = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
        if np.any(denom == 0):
            raise ValueError("Cosine distance requires nonzero vectors")
        distances[name] = float(np.mean(1 - np.clip(np.einsum("ij,ij->i", a, b) / denom, -1, 1)))
    return scores, distances


def evaluate_transfer(
    train, test, train_labels, test_labels, train_groups, test_groups, *, draws=2000, seed=42
):
    """Compare ordered feature matrices for one block, with disjoint train and test prompts."""
    if len(train_groups) != len(train_labels) or set(train_groups) & set(test_groups):
        raise ValueError("Mismatched train prompts or train/test leakage")
    scores, distances = fit_scores(train, test, train_labels)
    return dict(
        cosine_distance=distances,
        **summarize_scores(scores, test_labels, test_groups, draws=draws, seed=seed),
    )


def lexical_scores(train, test):
    """Binary token presence, smoothed inverse document frequency and online logistic regression."""
    counts = Counter(t for r in train for t in set(r["answer_ids"]))

    def vector(r):
        v = {
            t: 1 + math.log((1 + len(train)) / (1 + counts[t]))
            for t in sorted(set(r["answer_ids"]))
            if t in counts
        }
        norm = math.sqrt(sum(x * x for x in v.values()))
        return [(t, x / norm) for t, x in v.items()]

    examples = [(vector(r), int(r["label"])) for r in train]
    weights = defaultdict(float)

    def score(v):
        return sum(weights[t] * x for t, x in v)

    rng = random.Random(42)
    for epoch in range(10):
        rng.shuffle(examples)
        for v, label in examples:
            error = (label - 1 / (1 + math.exp(-score(v)))) / math.sqrt(1 + epoch)
            for t, x in v:
                weights[t] += error * x
    return np.array([score(vector(r)) for r in test])


def controls(train, test, records, *, positive_class="positive"):
    """Sensitivity checks on a preselected block. Missing classes make a control undefined."""
    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    y, truth = [np.array([r["label"] for r in records[s]]) for s in ("train", "test")]
    lengths, test_lengths = [np.array([len(r["answer_ids"]) for r in records[s]]) for s in ("train", "test")]
    scaler = StandardScaler().fit(train["bf16"])
    z = scaler.transform(train["bf16"])
    cutoff = np.median(lengths)
    tasks = [(positive_class, y, truth, c) for c in (0.1, 1.0, 10.0)] + [
        ("shuffled", np.random.default_rng(42).permutation(y), truth, 1.0),
        ("length", lengths > cutoff, test_lengths > cutoff, 1.0),
    ]
    checks = []
    for label, labels, heldout, c in tasks:
        model = fit(z, labels, c) if len(np.unique(labels)) == len(np.unique(heldout)) == 2 else None
        for k, x in test.items():
            auc = (
                float(roc_auc_score(heldout, model.decision_function(scaler.transform(x)))) if model else None
            )
            checks.append(dict(task=label, c=c, build=k, auroc=auc))
    prompts, index = np.unique([r["prompt_sha256"] for r in records["train"]], return_inverse=True)
    subsets = []
    for seed in range(42, 47):
        chosen = np.random.default_rng(seed).choice(len(prompts), int(0.8 * len(prompts)), replace=False)
        mask = np.isin(index, chosen)
        if len(np.unique(y[mask])) < 2:
            subsets.append(dict(seed=seed, auroc=None))
            continue
        scores, _ = fit_scores({k: x[mask] for k, x in train.items()}, test, y[mask])
        subsets.append(dict(seed=seed, auroc={k: float(roc_auc_score(truth, v)) for k, v in scores.items()}))
    return dict(sensitivity=checks, subsets=subsets)
