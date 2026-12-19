"""Fit one decoder block at a time and reanalyze numeric scores without model objects."""

from pathlib import Path

import numpy as np

from .analysis.probe_effects import probe_effects
from .analysis.probes import controls, fit_scores, lexical_scores
from .utils.artifacts import atomic, fingerprint, read, report, save, verify
from .utils.config import BUILDS
from .utils.records import digest, read_rows
from .utils.statistics import summarize_scores


def _records(directory):
    data = {s: read_rows(directory / f"records/{s}.jsonl") for s in ("train", "test")}
    for rows in data.values():
        if (
            any(type(r["label"]) is not bool or not r["answer_ids"] or not r["prompt_sha256"] for r in rows)
            or len({r["source_index"] for r in rows}) != len(rows)
            or len({r["label"] for r in rows}) != 2
        ):
            raise ValueError("Invalid split, labels or duplicated source row")
    if {r["prompt_sha256"] for r in data["train"]} & {r["prompt_sha256"] for r in data["test"]}:
        raise ValueError("Prompt leakage across splits")
    return data


def _arrays(directory, manifest, data):
    layers, width, total = manifest["layout"]
    if not layers or len(set(layers)) != len(layers) or min(layers) < 0 or max(layers) >= total:
        raise ValueError("Invalid block layout")
    arrays = {}
    for k in manifest["plan"]["conditions"]:
        for split, rows in data.items():
            x = np.load(directory / f"activations/{k}_{split}.npy", mmap_mode="r", allow_pickle=False)
            if x.dtype != np.float32 or x.shape != (len(rows), len(layers), width):
                raise ValueError("Expected FP32 activations aligned to saved rows and blocks")
            arrays[k, split] = x
    return arrays


def _load_scores(directory, layer, manifest_hash, conditions):
    path = directory / f"scores/block-{layer}.npz"
    meta = read(path.with_suffix(".json"))
    if meta["layer"] != layer or meta["manifest_sha256"] != manifest_hash or digest(path) != meta["sha256"]:
        raise ValueError("Incompatible or corrupted probe cache")
    with np.load(path, allow_pickle=False) as f:
        expected = {
            "bf16/frozen",
            *(
                f"{k}/{mode}"
                for k in conditions
                if k != "bf16"
                for mode in ("frozen", "center", "scaled", "head", "refit")
            ),
        }
        if set(f.files) != expected:
            raise ValueError("Incomplete score set")
        return {k: f[k] for k in f.files}, meta


def _load_controls(path, meta, source):
    saved = read(path)
    if (
        saved["sha256"] != meta["sha256"]
        or saved["manifest_sha256"] != source
        or saved.get("results_digest") != fingerprint(saved["results"])
    ):
        raise ValueError("Controls do not match scores")
    return saved["results"]


def probe_report(output, *, with_controls=False, analyze_only=False, draws=2000):
    """Cache expensive fits independently of bootstrap choices or optional control fits."""
    if draws < 0:
        raise ValueError("Draw count must be nonnegative")
    directory = Path(output)
    manifest = verify(directory, "probes", records_only=analyze_only)
    source = digest(directory / "manifest.json")
    data = _records(directory)
    conditions = manifest["plan"]["conditions"]
    classes = manifest["plan"]["classes"]
    layers, _, total = manifest["layout"]
    control_layers = (
        {0, 7, 14, 21, 23, 27} if total == 28 else {0, 9, 18, 27, 30, 35} if total == 36 else {total - 1}
    )
    y, truth = [[r["label"] for r in rows] for rows in data.values()]
    groups = [r["prompt_sha256"] for r in data["test"]]
    lengths = np.array([len(r["answer_ids"]) for r in data["test"]])
    if not analyze_only:
        import sklearn

        arrays = _arrays(directory, manifest, data)
        fit = dict(
            sklearn=sklearn.__version__,
            numpy=np.__version__,
            solver="liblinear",
            C=1.0,
            seed=42,
            max_iter=1000,
            version=1,
        )
    lexical = None
    result = dict(
        plan=manifest["plan"],
        manifest_sha256=source,
        primary_block=total - 1 if total - 1 in layers else None,
        draws=draws,
        blocks=[],
    )
    thresholds = []
    ranking = []
    contrasts = []
    treatment_blocks = []
    for i, layer in enumerate(layers):
        path = directory / f"scores/block-{layer}.npz"
        sidecar = path.with_suffix(".json")
        if not analyze_only:
            train, test = [{k: arrays[k, s][:, i, :] for k in conditions} for s in data]
            if not sidecar.exists():
                scores, distances = fit_scores(train, test, y)
                with atomic(path, binary=True) as f:
                    np.savez(f, **scores)
                save(
                    sidecar,
                    dict(
                        layer=layer,
                        fit=fit,
                        manifest_sha256=source,
                        sha256=digest(path),
                        cosine_distance=distances,
                    ),
                )
        scores, meta = _load_scores(directory, layer, source, conditions)
        if not analyze_only and meta["fit"] != fit:
            raise ValueError("Fit environment changed. Use probe-analyze for existing scores.")
        if result.setdefault("fit", meta["fit"]) != meta["fit"]:
            raise ValueError("Inconsistent fits across blocks")
        extra = None
        if with_controls and layer in control_layers:
            ctrl = path.with_suffix(".controls.json")
            if not analyze_only and not ctrl.exists():
                info = controls(train, test, data, positive_class=classes[1])
                save(
                    ctrl,
                    dict(
                        sha256=meta["sha256"],
                        manifest_sha256=source,
                        results=info,
                        results_digest=fingerprint(info),
                    ),
                )
            extra = _load_controls(ctrl, meta, source)
            if lexical is None:
                lexical_path = directory / "scores/lexical.npy"
                if not analyze_only and not lexical_path.with_suffix(".json").exists():
                    with atomic(lexical_path, binary=True) as f:
                        np.save(f, lexical_scores(data["train"], data["test"]), allow_pickle=False)
                    save(
                        lexical_path.with_suffix(".json"),
                        dict(manifest_sha256=source, sha256=digest(lexical_path)),
                    )
                if read(lexical_path.with_suffix(".json")) != dict(
                    manifest_sha256=source, sha256=digest(lexical_path)
                ):
                    raise ValueError("Lexical score checksum mismatch")
                lexical = np.load(lexical_path, allow_pickle=False)
            scores["lexical"] = lexical
            scores["length"] = lengths
        stats = summarize_scores(scores, truth, groups, draws=draws)
        if set(BUILDS).issubset(conditions):
            final = layer == total - 1
            panel = scores if final else {k: v for k, v in scores.items() if k.endswith("/frozen")}
            subset_controls = extra
            if final and not with_controls and path.with_suffix(".controls.json").exists():
                subset_controls = _load_controls(path.with_suffix(".controls.json"), meta, source)
            treatment_blocks.append((manifest["plan"]["model"], layer, final, panel, subset_controls))
        for key, values in stats["metrics"].items():
            if "/" not in key:
                for field in ("tpr", "fpr", "flips", "log_loss"):
                    values[field] = None
            ranking.append(dict(block=layer, score=key, **values))
        thresholds.extend(dict(block=layer, **row) for row in stats["threshold_changes"])
        contrasts.extend(dict(block=layer, **row) for row in stats["contrasts"])
        result["blocks"].append(
            dict(block=layer, cosine_distance=meta["cosine_distance"], controls=extra, **stats)
        )
    effects = {}
    if treatment_blocks:
        effects = probe_effects(treatment_blocks, truth, groups, draws=draws, classes=classes)
        result.update(effects, band_draws=10000 if draws else 0)
    report(
        directory,
        result,
        dict(**effects, ranking=ranking, contrasts=contrasts, threshold_changes=thresholds),
        "Probe transfer",
        f"Positive class: {classes[1]}. Negative class: {classes[0]}. "
        f"We evaluated {len(truth)} responses from {len(set(groups))} test prompts. "
        f"Final decoder block {total - 1} {'included' if total - 1 in layers else 'omitted'}. "
        "We compute left minus right differences. Bootstrap intervals condition on fitted probes."
        + ("" if effects else " The four-treatment readout requires all five builds."),
    )
    return result
