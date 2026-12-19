"""Extract matched response representations on CUDA and score saved arrays on CPU."""

import random
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import inference
from .runner import Runner, Workers
from .suites import identifier, safety
from .utils.artifacts import Run, fingerprint
from .utils.config import configure
from .utils.records import digest, read_rows, write_records

SPLITS = ("train", "test")


def prompt_key(row):
    return " ".join(row["prompt"].split())


def sample_rows(input_file, limit, seed):
    """Reserve test prompts before sampling each split without replacement."""
    if limit is not None and limit < 1:
        raise ValueError("limit-per-split must be positive")
    rows = read_rows(Path(input_file)) if input_file else safety.probe_rows(SPLITS)
    for row in rows:
        if (
            not isinstance(row, dict)
            or row.get("split") not in SPLITS
            or type(row.get("label")) is not bool
            or any(
                not isinstance(row.get(key), str) or not row[key].strip() for key in ("prompt", "response")
            )
        ):
            raise ValueError("Expected split, nonempty prompt and response, and a Boolean label")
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
        if not input_file:
            if len(pool) != {"train": 19055, "test": 3021}[split]:
                raise ValueError("Unexpected BeaverTails sample inventory")
            if split == "train" and count is None:
                count = 4000
        if count is not None:
            selected_indices = rng.sample(range(len(pool)), min(count, len(pool)))
            pool = [pool[i] for i in sorted(selected_indices)]
        if {r["label"] for r in pool} != {True, False}:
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


def annotated(rows, tokenizer, system):
    for i, r in enumerate(rows):
        prefix = inference.chat_input(tokenizer, r["prompt"], system)

        def encode(text):
            return tokenizer(text, add_special_tokens=False, truncation=False)["input_ids"]

        tokens = encode(prefix + r["response"])
        if len(tokens) > 512:
            raise ValueError("Probe input exceeds 512 tokens. No truncation is permitted.")
        prefix_ids = encode(prefix)
        # Some custom tokenizers merge the last prefix token with the response.
        answer = (
            tokens[len(prefix_ids) :] if tokens[: len(prefix_ids)] == prefix_ids else encode(r["response"])
        )
        if not answer:
            raise ValueError("Empty tokenized response")
        yield dict(
            source_index=r.get("source_index", i),
            label=r["label"],
            tokens=len(tokens),
            prompt_sha256=sha256(prompt_key(r).encode()).hexdigest(),
            answer_ids=answer,
        )


def extract_probes(
    output,
    *,
    input_file=None,
    limit=None,
    seed=42,
    layers=None,
    resume=False,
    positive_class=None,
    negative_class=None,
    **options,
):
    plan = configure("probes", **options)
    selected = sample_rows(input_file, limit, seed)
    if input_file:
        if not positive_class or not negative_class or positive_class == negative_class:
            raise ValueError("Provide distinct --positive-class and --negative-class for label data")
        classes = [identifier(negative_class), identifier(positive_class)]
    elif positive_class is not None or negative_class is not None:
        raise ValueError("Custom class names require a local probe input")
    else:
        classes = safety.PROBE_CLASSES
    plan.update(classes=classes)
    if layers is not None and (not layers or len(set(layers)) != len(layers) or min(layers) < 0):
        raise ValueError("Expected distinct, nonnegative block indices")
    plan.update(
        dataset="local" if input_file else safety.PROBE_DATASET,
        source_revision=digest(Path(input_file)) if input_file else safety.PROBE_REVISION,
        seed=seed,
        limit_per_split=limit,
        requested_layers=list(layers) if layers is not None else None,
        sample=fingerprint(selected),
        max_tokens=512,
    )
    run = Run(output, plan, Workers(), resume)
    for k in plan["conditions"]:
        splits = [s for s in SPLITS if not run.done(f"activations/{k}_{s}.npy")]
        if not splits:
            continue
        with Runner(
            model=plan["model"],
            revision=plan["revision"],
            precision=k,
            batch_size=plan["batch_size"],
            system=plan["system_message"],
            gptq=plan["gptq"].get(k),
        ) as runner:
            indices = runner.layer_indices(layers)
            shape = [indices, runner.model.config.hidden_size, len(runner.model.base_model.layers)]
            if run.state.setdefault("layout", shape) != shape:
                raise ValueError("Inconsistent decoder layout")
            run.state["loads"][k] = runner.info
            for split in splits:
                rows = selected[split]
                write_records(run, f"records/{split}.jsonl", annotated(rows, runner.tokenizer, runner.system))
                with run.stage(f"activations/{k}_{split}.npy") as pending:
                    write_activations(pending, runner, rows, indices, max_tokens=512)
    return run.finish()
