"""Offline control versus treatment reports from verified research-format runs."""

from pathlib import Path

from . import suites
from .analysis.behavior import integrity
from .analysis.probe_effects import probe_effects
from .analysis.treatment import TARGETS
from .transfer import _load_controls, _load_scores, _records
from .utils.artifacts import report, verify
from .utils.config import BUILDS, PRESETS, checkpoint
from .utils.records import digest
from .workflow import read_behavior


def _check_plan(plan, pins):
    if not set(BUILDS).issubset(plan["conditions"]):
        raise ValueError("Treatment reports require BF16, INT8, NF4, GPTQ-INT8 and GPTQ-INT4")
    if plan["kind"] == "scores":
        raise ValueError("Treatment reports require pinned checkpoints, unavailable for imported scores")
    name = plan["model"]
    identity = {
        "bf16": checkpoint(name, plan["revision"]),
        **{k: checkpoint(*plan["gptq"][k]) for k in BUILDS[3:]},
    }
    preset = plan["preset"]
    if preset is not None and identity != PRESETS.get(preset):
        raise ValueError("Checkpoint pins disagree with preset")
    if pins.setdefault(name, identity) != identity:
        raise ValueError("Inconsistent checkpoint revisions across runs")
    return name


def _inventory(plans, plan, fields):
    key = tuple(plan[field] for field in fields)
    if plans.setdefault(plan["kind"], key) != key:
        raise ValueError(f"Inconsistent {plan['kind']} dataset, judge, policy or sample")


def _blocks(runs):
    fit = None
    for name, (directory, manifest, source) in runs.items():
        layers, _, total = manifest["layout"]
        if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= total:
            raise ValueError("Invalid decoder block selection")
        for layer in layers:
            scores, meta = _load_scores(directory, layer, source, BUILDS)
            if fit is None:
                fit = meta["fit"]
            if meta["fit"] != fit:
                raise ValueError("Inconsistent probe fit settings")
            final = layer == total - 1
            controls = directory / f"scores/block-{layer}.controls.json"
            extra = _load_controls(controls, meta, source) if final and controls.exists() else None
            yield name, layer, final, scores, extra


def treatment_report(output, *, behavior=(), probes=(), logistic=False, draws=2000, band_draws=10000):
    """Write a new aggregate report. Checkpoint differences use later minus earlier input order."""
    if not behavior and not probes:
        raise ValueError("Provide --behavior and/or --probes research runs")
    if logistic and len(behavior) < 2:
        raise ValueError("--logistic requires at least two behavioral runs")
    if draws < 0 or band_draws < 0:
        raise ValueError("Draw counts must be nonnegative")
    destination = Path(output)
    if destination.exists():
        raise FileExistsError("Use a fresh output directory for the combined report")
    sources, notes = [], []
    pins, inventories, panels, runs = {}, {}, {}, {}
    tables = {}
    for path in map(Path, behavior):
        plan, endpoints, _, _ = read_behavior(path)
        name = _check_plan(plan, pins)
        if name in panels:
            raise ValueError("Duplicate behavior checkpoint")
        behavior_plan = plan
        _inventory(
            inventories,
            dict(
                plan, policy_version=plan.get("policy_version"), scorer_packages=plan.get("scorer_packages")
            ),
            (
                "dataset",
                "dataset_revision",
                "judge",
                "judge_revision",
                "sample",
                "suite",
                "suite_version",
                "endpoints",
                "incomplete",
                "policy_version",
                "scorer_packages",
            ),
        )
        panels[name] = endpoints
        sources.append(
            dict(
                checkpoint=name,
                kind="behavior",
                manifest_sha256=digest(path / "manifest.json"),
                repetition_penalty=plan["repetition_penalty"],
                reply_budget=plan["reply_budget"],
                batch_size=plan["batch_size"],
                final_block=None,
            )
        )
    test = None
    for path in map(Path, probes):
        manifest = verify(path, "probes", records_only=True)
        plan = manifest["plan"]
        name = _check_plan(plan, pins)
        if name in runs:
            raise ValueError("Duplicate probe checkpoint")
        classes = plan["classes"]
        _inventory(inventories, plan, ("dataset", "source_revision", "sample", "classes"))
        rows = _records(path)["test"]
        keys = [(r["source_index"], r["prompt_sha256"], r["label"]) for r in rows]
        if test is not None and test != keys:
            raise ValueError("Held-out answer order, prompt groups or labels differ")
        test = keys
        source = digest(path / "manifest.json")
        runs[name] = path, manifest, source
        layers, _, total = manifest["layout"]
        final = total - 1 if total - 1 in layers else None
        if final is None:
            notes.append(f"{name} omits its final block. Only its extracted blocks enter the depth analysis.")
        sources.append(
            dict(
                checkpoint=name,
                kind="probes",
                manifest_sha256=source,
                repetition_penalty=None,
                reply_budget=None,
                batch_size=plan["batch_size"],
                final_block=final,
            )
        )
    settings = dict(control="bf16", weights={k: 0.25 for k in TARGETS}, seed=42)
    if panels:
        settings.update(behavior_draws=10000, logistic=logistic)
        directions = behavior_plan["endpoints"]
        settings.update(
            suite=behavior_plan["suite"],
            endpoints=directions,
            policy_version=behavior_plan.get("policy_version"),
        )
        tables.update(suites.treatment_effects(behavior_plan, panels, logistic=logistic))
        tables["integrity"] = [
            dict(
                checkpoint=r["checkpoint"],
                endpoint=r["endpoint"],
                **integrity(panels[r["checkpoint"]][r["endpoint"]], r, directions[r["endpoint"]]),
            )
            for r in tables["paired_tests"]
        ]
        if len(panels) > 1:
            for endpoint in dict.fromkeys(row["endpoint"] for row in tables["omnibus_tests"]):
                if not any(r["endpoint"] == endpoint for r in tables["checkpoint_interactions"]):
                    notes.append(f"No complete prompts across checkpoints for {endpoint}.")
    if runs:
        settings.update(
            classes=classes,
            probe_draws=draws,
            band_draws=band_draws if draws else 0,
            test_answers=len(test),
            test_prompts=len({r[1] for r in test}),
        )
        probe_tables = probe_effects(
            _blocks(runs),
            [r[2] for r in test],
            [r[1] for r in test],
            draws=draws,
            band_draws=band_draws,
            classes=classes,
        )
        for key, rows in probe_tables.items():
            tables.setdefault(key, []).extend(rows)
    tables = {k: v for k, v in tables.items() if v}
    tables["sources"] = sources
    result = dict(settings=settings, checkpoints=pins, notes=notes, **tables)
    destination.mkdir(parents=True, exist_ok=False)
    report(
        destination,
        result,
        tables,
        "Control vs. treatment",
        "Contrasts use BF16 at the same checkpoint. Interactions subtract the earlier input from the later one. "
        "Decoding settings can differ across checkpoints. " + " ".join(notes),
    )
    return result
