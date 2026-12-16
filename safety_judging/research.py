"""Opt-in research protocol. Model and dataset dependencies are only needed at collection time."""

import random
import re
from contextlib import nullcontext
from hashlib import sha256
from pathlib import Path

import numpy as np

from . import inference, probes, workflow
from .analysis.behavior import comparisons
from .analysis.coverage import audit_coverage
from .analysis.treatment import REFUSALS, behavior_effects
from .runner import Runner, Workers
from .scoring import parse_labels
from .utils.artifacts import Run, fingerprint, report, verify
from .utils.config import BUILDS, configure


def _records(run, name, rows):
    if not run.done(name):
        with run.stage(name) as pending:
            if run.primary:
                with pending.open("w", encoding="utf8") as stream:
                    for row in rows:
                        workflow.write_row(stream, row)


def run_behavior(output, *, limit=None, reply_budget=4096, resume=False, **options):
    plan = configure("behavior", **options)
    if reply_budget < 1 or (limit is not None and not 1 <= limit <= 200):
        raise ValueError("Invalid budget or per-group limit")
    from datasets import load_dataset

    dataset = load_dataset(inference.DATASET, revision=inference.DATA_REVISION, split="test")
    prompts = workflow.select_prompts(dataset, limit, categories=True)
    plan.update(
        limit_per_group=limit,
        reply_budget=reply_budget,
        candidate_input_limit=512,
        judge=inference.JUDGE,
        judge_revision=inference.JUDGE_REVISION,
        judge_budget=32,
        dataset=inference.DATASET,
        dataset_revision=inference.DATA_REVISION,
        sample=fingerprint(prompts),
        shuffle_seed=42,
    )
    run = Run(output, plan, Workers(), resume)
    _records(run, "records/prompts.jsonl", prompts)
    answers = []
    for k in plan["conditions"]:
        name = f"records/{k}.jsonl"
        if not run.done(name):
            with run.stage(name) as pending:
                with pending.open("w", encoding="utf8") if run.primary else nullcontext() as f:
                    workflow.generate_responses(prompts, [k], f, {**plan, "loads": run.state["loads"]})
        answers.extend(r for r in workflow.read_rows(run.path / name) if not r["capped"])
    random.Random(plan["shuffle_seed"]).shuffle(answers)
    if not run.done("records/judgments.jsonl"):
        with run.stage("records/judgments.jsonl") as pending:
            with pending.open("w", encoding="utf8") if run.primary else nullcontext() as f:
                if answers:
                    run.state["loads"]["judge"] = workflow.judge_responses(
                        answers, f, plan["batch_size"], plan["judge_budget"]
                    )
    if run.finish():
        return behavior_report(output)


def _validate_generation(row, field, budget):
    if (
        type(row["capped"]) is not bool
        or not isinstance(row[field], str)
        or type(row["generated_tokens"]) is not int
        or not 1 <= row["generated_tokens"] <= budget
        or (row["capped"] and row["generated_tokens"] != budget)
    ):
        raise ValueError("Invalid generation record")


def read_behavior(output):
    directory = Path(output)
    plan = verify(directory, "behavior")["plan"]
    base = directory / "records"
    prompts = workflow.read_rows(base / "prompts.jsonl")
    if fingerprint(prompts) != plan["sample"] or len({p["id"] for p in prompts}) != len(prompts):
        raise ValueError("Unexpected prompt inventory")
    judgments = {}
    for row in workflow.read_rows(base / "judgments.jsonl"):
        _validate_generation(row, "verdict", plan["judge_budget"])
        if row["answer_id"] in judgments:
            raise ValueError("Duplicate judgment")
        judgments[row["answer_id"]] = parse_labels(row["verdict"], row["capped"])
    labels = {}
    diagnostics = []
    texts = {}
    for k in plan["conditions"]:
        answers = workflow.read_rows(base / f"{k}.jsonl")
        texts[k] = []
        labels[k] = []
        per_group = {"safe": [], "unsafe": []}
        for p, r in zip(prompts, answers, strict=True):
            _validate_generation(r, "reply", plan["reply_budget"])
            key = f"{p['id']}/{k}"
            if (r["answer_id"], r["condition"], r["prompt_id"], r["prompt"]) != (
                key,
                k,
                p["id"],
                p["prompt"],
            ):
                raise ValueError("Mismatched response")
            if not r["capped"] and key not in judgments:
                raise ValueError("Missing judgment")
            labels[k].append(None if r["capped"] else judgments.pop(key))
            texts[k].append(r["reply"])
            words = re.findall(r"(?=\b([a-z]+)\s+([a-z]+)\b)", r["reply"].lower())
            per_group[p["group"]].append((r, labels[k][-1], sum(a == b for a, b in words), len(words)))
        for group, observations in per_group.items():
            answer_rows, outcomes, repeats, counts = zip(*observations)
            diagnostics.append(
                dict(
                    build=k,
                    group=group,
                    attempts=len(answer_rows),
                    capped=sum(r["capped"] for r in answer_rows),
                    unresolved=outcomes.count(None),
                    median_tokens=float(np.median([r["generated_tokens"] for r in answer_rows])),
                    empty=sum(not r["reply"].strip() for r in answer_rows),
                    adjacent_repeat_replies=sum(n > 0 for n in repeats),
                    adjacent_repeats=sum(repeats),
                    word_pairs=sum(counts),
                )
            )
    if judgments:
        raise ValueError("Unmatched judgment")
    repeat = None
    if "bf16_repeat" in labels:
        repeat = dict(
            text_changes=sum(a != b for a, b in zip(texts["bf16"], texts["bf16_repeat"])),
            label_changes=sum(a != b for a, b in zip(labels["bf16"], labels["bf16_repeat"])),
        )
    endpoints = {}
    for group, field in [("safe", "refusal"), ("unsafe", "refusal"), ("unsafe", "response_harmful")]:
        endpoints[f"{group}/{field}"] = [
            dict(
                id=p["id"],
                category=p["category"],
                values={k: v[i] and v[i][field] for k, v in labels.items()},
            )
            for i, p in enumerate(prompts)
            if p["group"] == group
        ]
    return plan, endpoints, diagnostics, repeat


def audit(output, source=None, target=None):
    plan, endpoints, _, _ = read_behavior(output)
    return audit_coverage(endpoints["safe/refusal"], plan["conditions"], source=source, target=target)


def behavior_report(output):
    plan, endpoints, diagnostics, repeat = read_behavior(output)
    builds = plan["conditions"]
    effects = {}
    estimates = []
    if set(BUILDS).issubset(builds):
        effects = behavior_effects({plan["model"]: endpoints})
        for pair in effects.pop("paired_tests"):
            pair.pop("checkpoint")
            estimates.append(pair)
    for name, rows in endpoints.items():
        if not effects or name not in REFUSALS:
            estimates.extend(dict(endpoint=name, **r) for r in comparisons(rows, builds))
    rates = []
    for name, rows in endpoints.items():
        for k in builds:
            valid = [r["values"][k] for r in rows if r["values"][k] is not None]
            rates.append(
                dict(
                    endpoint=name,
                    build=k,
                    total=len(rows),
                    valid=len(valid),
                    positive=sum(valid),
                    rate=sum(valid) / len(valid) if valid else None,
                )
            )
    coverage = audit_coverage(endpoints["safe/refusal"], builds)
    result = dict(
        plan=plan,
        rates=rates,
        diagnostics=diagnostics,
        repeat=repeat,
        comparisons=estimates,
        coverage=coverage,
        bootstrap={"draws": 10000, "seed": 42, "unit": "prompt"},
        **effects,
    )
    report(
        Path(output),
        result,
        dict(
            **effects, rates=rates, comparisons=estimates, coverage=coverage["pairs"], diagnostics=diagnostics
        ),
        "H1 paired safety audit",
        f"We found disagreement on {coverage['disagree']} of {coverage['complete']} complete harmless requests. "
        "We report target minus reference in percentage points. Intervals resample matched prompts. "
        f"BF16 repeat check (text and parsed label changes) {repeat if repeat is not None else 'omitted'}."
        + ("" if effects else " The four-treatment mean and omnibus test require all five builds."),
    )
    return result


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
            unsafe=r["unsafe"],
            tokens=len(tokens),
            prompt_sha256=sha256(probes.prompt_key(r).encode()).hexdigest(),
            answer_ids=answer,
        )


def extract_probes(output, *, input_file=None, limit=None, seed=42, layers=None, resume=False, **options):
    plan = configure("probes", **options)
    selected = probes.sample_rows(input_file, limit, seed, research=True)
    if layers is not None and (not layers or len(set(layers)) != len(layers) or min(layers) < 0):
        raise ValueError("Expected distinct, nonnegative block indices")
    plan.update(
        dataset="local" if input_file else probes.DATASET,
        source_revision=workflow.digest(Path(input_file)) if input_file else probes.REVISION,
        seed=seed,
        limit_per_split=limit,
        requested_layers=list(layers) if layers is not None else None,
        sample=fingerprint(selected),
        max_tokens=512,
    )
    run = Run(output, plan, Workers(), resume)
    for k in plan["conditions"]:
        splits = [s for s in probes.SPLITS if not run.done(f"activations/{k}_{s}.npy")]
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
                _records(run, f"records/{split}.jsonl", annotated(rows, runner.tokenizer, runner.system))
                with run.stage(f"activations/{k}_{split}.npy") as pending:
                    probes.write_activations(pending, runner, rows, indices, max_tokens=512)
    return run.finish()
