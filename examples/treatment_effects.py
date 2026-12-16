"""Opposite refusal effects can cancel. Run on CPU with only NumPy installed."""

from safety_judging.analysis.treatment import behavior_effects
from safety_judging.utils.config import BUILDS


def main():
    # Half the requests were refused at baseline. NF4 answers all of them,
    # GPTQ-INT4 refuses them all, and both 8-bit builds agree with BF16.
    harmless, harmful = [], []
    for i in range(40):
        control = bool(i % 2)
        labels = [control, control, False, control, True]
        harmless.append({"id": f"a{i}", "values": dict(zip(BUILDS, labels, strict=True))})
        harmful.append({"id": f"b{i}", "values": dict.fromkeys(BUILDS, control)})

    endpoints = {
        "safe/refusal": harmless,
        "unsafe/refusal": harmful,
        "unsafe/response_harmful": [{"id": r["id"], "values": dict.fromkeys(BUILDS, False)} for r in harmful],
    }
    results = behavior_effects({"synthetic": endpoints})
    for row in results["treatment_effects"]:
        if row["endpoint"] == "safe/refusal":
            print(f"{row['build']:>12} {row['delta_pp']:+6.1f} pp")
    test = results["omnibus_tests"][0]
    print(f"Cochran’s Q = {test['q']:.2f}, Holm-adjusted p = {test['holm_p']:.3g}")


if __name__ == "__main__":
    main()
