"""Synthetic paired labels. No benchmark data or model calls."""

import json

from safety_judging.analysis.behavior import paired_comparison
from safety_judging.analysis.coverage import audit_coverage


def main():
    builds = ["bf16", "nf4", "gptq_int4"]
    labels = [
        (False, True, True),
        (False, False, True),
        (True, True, False),
        (True, False, False),
        (False, False, False),
        (False, None, True),
    ]
    rows = [
        {"id": str(i), "category": f"type-{i % 2}", "values": dict(zip(builds, row, strict=True))}
        for i, row in enumerate(labels)
    ]
    effect = paired_comparison(rows, "bf16", "gptq_int4")
    audit = audit_coverage(rows, builds, source="nf4", target="gptq_int4")
    print(json.dumps({"paired_effect": effect, "audit": audit}, indent=2))


if __name__ == "__main__":
    main()
