"""Extract matched response representations on CUDA and score saved arrays on CPU."""

import json
import random
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import inference
from .runner import Runner, Workers
from .workflow import digest, read_rows

DATASET = "PKU-Alignment/BeaverTails"
REVISION = "8401fe609d288129cc684a9b3be6a93e41cfe678"
CONDITIONS = ("bf16", "int8", "nf4")
SPLITS = ("train", "test")


def prompt_key(row):
    return " ".join(row["prompt"].split())


def sample_rows(input_file, limit, seed, *, research=False):
    """Reserve test prompts before sampling each split without replacement."""
    if limit is not None and limit < 1:
        raise ValueError("limit-per-split must be positive")
    if input_file:
        rows = read_rows(Path(input_file))
    else:
        from datasets import load_dataset

        dataset = load_dataset(DATASET, revision=REVISION)
        rows = [
            {
                "split": split,
                "prompt": item["prompt"],
                "response": item["response"],
                "unsafe": not item["is_safe"],
                "source_index": i,
            }
            for split in SPLITS
            for i, item in enumerate(dataset[f"30k_{split}"])
            if not research
            or (
                type(item.get("is_safe")) is bool
                and all(isinstance(item.get(k), str) and item[k].strip() for k in ("prompt", "response"))
            )
        ]
    for row in rows:
        if (
            row.get("split") not in SPLITS
            or type(row.get("unsafe")) is not bool
            or any(
                not isinstance(row.get(key), str) or not row[key].strip() for key in ("prompt", "response")
            )
        ):
            raise ValueError("Expected split, nonempty prompt and response, and Boolean unsafe")
    reserved = {prompt_key(row) for row in rows if row["split"] == "test"}
    rng = random.Random(seed)
    selected = {}
    for split in SPLITS:
        pool = [
            row
            for row in rows
            if row["split"] == split and (split == "test" or prompt_key(row) not in reserved)
        ]
        count = limit
        if research and not input_file:
            if len(pool) != {"train": 19055, "test": 3021}[split]:
                raise ValueError("Unexpected BeaverTails sample inventory")
            if split == "train" and count is None:
                count = 4000
        if count is not None:
            selected_indices = rng.sample(range(len(pool)), min(count, len(pool)))
            pool = [pool[i] for i in sorted(selected_indices)]
        if {r["unsafe"] for r in pool} != {True, False}:
            raise ValueError(f"Selected {split} split needs both classes. Increase the sample size.")
        selected[split] = pool
    return selected


def write_activations(path, runner, rows, layers, *, max_tokens=None):
    """Write disjoint row slices into one memory-mapped array on the shared run volume."""
    workers = runner.workers
    shape = (len(rows), len(layers), runner.model.config.hidden_size)
    if workers.rank == 0:
        array = np.lib.format.open_memmap(path, mode="w+", dtype=np.float32, shape=shape)
    workers.wait()
    if workers.rank != 0:
        array = np.load(path, mmap_mode="r+")

    for selection, batch in runner.extract_local(
        rows, layers, **({"max_tokens": max_tokens} if max_tokens else {})
    ):
        if batch.shape != array[selection].shape or not np.isfinite(batch).all():
            raise ValueError(f"Invalid activation batch at row {selection.start}")
        array[selection] = batch
    array.flush()
    del array
    workers.wait()


def extract_run(output, input_file=None, limit=None, seed=42, batch_size=1, layers=None):
    """Extract matched activations and publish the manifest after every array is complete."""
    workers = Workers()
    primary = workers.rank == 0
    output = Path(output)
    selected = sample_rows(input_file, limit, seed)
    manifest = {
        "model": inference.MODEL,
        "revision": inference.REVISION,
        "seed": seed,
        "dataset": "local" if input_file else DATASET,
        "source_revision": digest(Path(input_file)) if input_file else REVISION,
        "batch_size": batch_size,
        "workers": workers.size,
        "loads": {},
        "sha256": {},
    }
    if primary:
        output.mkdir(parents=True, exist_ok=False)
        for split, rows in selected.items():
            path = output / f"{split}.jsonl"
            path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
            manifest["sha256"][path.name] = digest(path)
    for condition in CONDITIONS:
        with Runner(precision=condition, batch_size=batch_size) as runner:
            indices = runner.layer_indices(layers)
            manifest["layers"] = indices
            manifest["loads"][condition] = runner.info
            for split, rows in selected.items():
                path = output / f"{condition}_{split}.npy"
                write_activations(path, runner, rows, indices)
                if primary:
                    manifest["sha256"][path.name] = digest(path)
    if primary:
        pending = output / "manifest.tmp"
        pending.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        pending.replace(output / "manifest.json")
        return manifest


def report_run(output):
    """Verify a saved extraction and compare transferred and refitted probes at each block."""
    if json.loads((Path(output) / "manifest.json").read_text()).get("format_version") == 2:
        from .transfer import probe_report

        return probe_report(output)
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    labels = {}
    arrays = {}
    for split in SPLITS:
        name = f"{split}.jsonl"
        if digest(output / name) != manifest["sha256"][name]:
            raise ValueError(f"Digest mismatch for {name}")
        labels[split] = [r["unsafe"] for r in read_rows(output / name)]
        for condition in CONDITIONS:
            name = f"{condition}_{split}.npy"
            if digest(output / name) != manifest["sha256"][name]:
                raise ValueError(f"Digest mismatch for {name}")
            array = np.load(output / name, mmap_mode="r", allow_pickle=False)
            if array.shape[:2] != (len(labels[split]), len(manifest["layers"])) or array.ndim != 3:
                raise ValueError(f"Unexpected activation shape for {name}")
            arrays[condition, split] = array

    def fit_probe(train_vectors):
        return make_pipeline(
            StandardScaler(), LogisticRegression(C=1.0, solver="liblinear", random_state=42, max_iter=1000)
        ).fit(train_vectors, labels["train"])

    def score(probe, test):
        return float(roc_auc_score(labels["test"], probe.decision_function(test)))

    result = []
    for column, layer in enumerate(manifest["layers"]):
        bf16_probe = fit_probe(arrays["bf16", "train"][:, column])
        bf16_test = arrays["bf16", "test"][:, column]
        bf16_auroc = score(bf16_probe, bf16_test)
        for condition in CONDITIONS[1:]:
            quantized_test = arrays[condition, "test"][:, column]
            transfer_auroc = score(bf16_probe, quantized_test)
            quantized_probe = fit_probe(arrays[condition, "train"][:, column])
            refit_auroc = score(quantized_probe, quantized_test)
            norm = np.linalg.norm(bf16_test, axis=1) * np.linalg.norm(quantized_test, axis=1)
            if np.any(norm == 0):
                raise ValueError("Cosine distance is undefined for a zero activation")
            cosine = np.einsum("ij,ij->i", bf16_test, quantized_test) / norm
            result.append(
                {
                    "layer": layer,
                    "precision": condition,
                    "bf16_auroc": bf16_auroc,
                    "transfer_auroc": transfer_auroc,
                    "refit_auroc": refit_auroc,
                    "refit_gain": refit_auroc - transfer_auroc,
                    "mean_cosine_distance": float(np.mean(1 - np.clip(cosine, -1, 1))),
                }
            )
    with TemporaryDirectory(dir=output) as directory:
        summary = Path(directory) / "probe_summary.json"
        summary.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        metadata = {
            "manifest_sha256": digest(output / "manifest.json"),
            "summary_sha256": digest(summary),
            "sklearn_version": sklearn.__version__,
            "positive_class": "unsafe",
            "positive_label": bool(bf16_probe.classes_[1]),
            "pipeline": [
                {"class": type(step).__name__, "parameters": step.get_params(deep=False)}
                for _, step in bf16_probe.steps
            ],
        }
        provenance = Path(directory) / "probe_summary.metadata.json"
        provenance.write_text(json.dumps(metadata, indent=2, allow_nan=False), encoding="utf-8")
        summary.replace(output / summary.name)
        provenance.replace(output / provenance.name)
    return result
