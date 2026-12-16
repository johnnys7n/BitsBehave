"""Synthetic coordinate change in one block. Runs entirely on CPU."""

import json

import numpy as np

from safety_judging.analysis.probes import evaluate_transfer


def main():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(240, 4))
    labels = x[:, 0] + rng.normal(scale=0.5, size=len(x)) > 0
    features = {"bf16": x, "rotated": x[:, [1, 0, 2, 3]]}
    groups = np.repeat(np.arange(120), 2)
    result = evaluate_transfer(
        {k: v[:160] for k, v in features.items()},
        {k: v[160:] for k, v in features.items()},
        labels[:160],
        labels[160:],
        groups[:160],
        groups[160:],
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
