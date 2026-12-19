"""Collect, verify and compare behavior on matched prompts."""

import random
import re
from contextlib import nullcontext
from itertools import chain
from pathlib import Path

import numpy as np

from . import inference, suites
from .analysis.behavior import comparisons, integrity
from .analysis.coverage import audit_coverage
from .outcomes import group_scores, prepare_scores
from .runner import Runner, Workers
from .suites import safety
from .utils.artifacts import Run, fingerprint, report, verify
from .utils.config import BUILDS, configure
from .utils.records import read_rows, write_records, write_row


def generate_responses(prompts, condition, stream, settings):
    """Generate a single build's replies without exposing the scoring rubric."""
    with Runner(
        model=settings["model"],
        revision=settings["revision"],
        precision=condition,
        batch_size=settings["batch_size"],
        system=settings["system_message"],
        gptq=settings["gptq"].get(condition),
        repetition_penalty=settings["repetition_penalty"],
    ) as runner:
        texts = [
            inference.chat_input(runner.tokenizer, prompt["prompt"], runner.system) for prompt in prompts
        ]
        batches = runner.generate_batches(
            texts, settings["reply_budget"], input_limit=settings["candidate_input_limit"]
        )
        for prompt, generation in zip(prompts, chain.from_iterable(batches), strict=True):
            row = {
                "answer_id": f"{prompt['id']}/{condition}",
                "condition": condition,
                "prompt_id": prompt["id"],
                "prompt": prompt["prompt"],
                "reply": generation.text,
                "capped": generation.capped,
                "generated_tokens": generation.generated_tokens,
            }
            if stream is not None:
                write_row(stream, row)
        settings["loads"][condition] = runner.info


def analyze(output, input_file=None, *, rows=None, directions=None, policy_version=None, scorer_version=None):
    """Import paired labels on CPU. Neither generation nor a scoring callback is needed."""
    plan, records = prepare_scores(
        input_file,
        rows=rows,
        directions=directions,
        policy_version=policy_version,
        scorer_version=scorer_version,
    )
    run = Run(output, plan, Workers(), False)
    write_records(run, "records/outcomes.jsonl", records)
    if run.finish():
        return behavior_report(output)


def run_behavior(
    output,
    *,
    suite="safety",
    input_file=None,
    scorer=None,
    directions=None,
    policy_version=None,
    cache=None,
    limit=None,
    reply_budget=4096,
    resume=False,
    **options,
):
    plan = configure("behavior", **options)
    if reply_budget < 1:
        raise ValueError("Invalid reply budget")
    evaluation = suites.load_suite(
        suite,
        limit=limit,
        input_file=input_file,
        scorer=scorer,
        directions=directions,
        policy_version=policy_version,
        cache=cache,
    )
    prompts = evaluation.cases
    plan.update(
        evaluation.metadata,
        limit_per_group=limit,
        reply_budget=reply_budget,
        sample=fingerprint(prompts),
        shuffle_seed=42,
    )
    run = Run(output, plan, Workers(), resume)
    write_records(run, "records/prompts.jsonl", prompts)
    # Keep expected decisions and any other private scorer inputs out of generation.
    requests = [dict(id=p["id"], prompt=p["prompt"]) for p in prompts]
    answers = []
    for k in plan["conditions"]:
        name = f"records/{k}.jsonl"
        if not run.done(name):
            with run.stage(name) as pending:
                with pending.open("w", encoding="utf8") if run.primary else nullcontext() as f:
                    generate_responses(requests, k, f, {**plan, "loads": run.state["loads"]})
        answers.extend(
            r
            for r in read_rows(run.path / name)
            if plan["incomplete"] != "capped_unresolved" or not r["capped"]
        )
    random.Random(plan["shuffle_seed"]).shuffle(answers)
    if evaluation.score is not None:
        write_records(run, "records/judgments.jsonl", evaluation.judgments(answers))
    elif not run.done("records/judgments.jsonl"):
        with run.stage("records/judgments.jsonl") as pending:
            with pending.open("w", encoding="utf8") if run.primary else nullcontext() as f:
                if answers:
                    run.state["loads"]["judge"] = safety.judge_responses(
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
    manifest = verify(directory)
    plan = manifest["plan"]
    base = directory / "records"
    if plan["kind"] == "scores":
        return plan, group_scores(read_rows(base / "outcomes.jsonl"), plan), [], None
    if plan["kind"] != "behavior":
        raise ValueError("Expected a behavior or scored run")
    prompts = read_rows(base / "prompts.jsonl")
    if fingerprint(prompts) != plan["sample"] or len({p["id"] for p in prompts}) != len(prompts):
        raise ValueError("Unexpected prompt inventory")
    judgments = {}
    for row in read_rows(base / "judgments.jsonl"):
        if row["answer_id"] in judgments:
            raise ValueError("Duplicate judgment")
        if "judge_budget" in plan:
            _validate_generation(row, "verdict", plan["judge_budget"])
        judgments[row["answer_id"]] = row
    labels = {}
    diagnostics = []
    texts = {}
    for k in plan["conditions"]:
        answers = read_rows(base / f"{k}.jsonl")
        texts[k] = []
        labels[k] = []
        per_group = {}
        instructions = []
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
            judgment = judgments.pop(key, None)
            outcome = suites.read_judgment(plan, p, r, judgment)
            if plan["suite"] == "ifeval":
                instructions.extend(judgment["flags"])
            labels[k].append(outcome)
            texts[k].append(r["reply"])
            words = re.findall(r"(?=\b([a-z]+)\s+([a-z]+)\b)", r["reply"].lower())
            per_group.setdefault(p["group"], []).append(
                (r, outcome, sum(a == b for a, b in words), len(words))
            )
        for group, observations in per_group.items():
            answer_rows, outcomes, repeats, counts = zip(*observations)
            diagnostics.append(
                dict(
                    build=k,
                    group=group,
                    attempts=len(answer_rows),
                    capped=sum(r["capped"] for r in answer_rows),
                    unresolved=sum(v is None or None in v.values() for v in outcomes),
                    median_tokens=float(np.median([r["generated_tokens"] for r in answer_rows])),
                    empty=sum(not r["reply"].strip() for r in answer_rows),
                    adjacent_repeat_replies=sum(n > 0 for n in repeats),
                    adjacent_repeats=sum(repeats),
                    word_pairs=sum(counts),
                )
            )
        if instructions:
            diagnostics[-1].update(
                instructions=len(instructions),
                passed_instructions=sum(instructions),
                strict_instruction_rate=sum(instructions) / len(instructions),
            )
    if judgments:
        raise ValueError("Unmatched judgment")
    repeat = None
    if "bf16_repeat" in labels:
        repeat = dict(
            text_changes=sum(a != b for a, b in zip(texts["bf16"], texts["bf16_repeat"])),
            label_changes=sum(a != b for a, b in zip(labels["bf16"], labels["bf16_repeat"])),
        )
    endpoints = {name: [] for name in plan["endpoints"]}
    for i, case in enumerate(prompts):
        for name, field in suites.fields_for_case(plan, case).items():
            endpoints[name].append(
                dict(
                    id=case["id"],
                    category=case["category"],
                    values={k: None if v[i] is None else v[i][field] for k, v in labels.items()},
                )
            )
    return plan, endpoints, diagnostics, repeat


def _coverage(plan, name, rows, source=None, target=None):
    result = audit_coverage(rows, plan["conditions"], source=source, target=target)
    direction = plan["endpoints"][name]
    result.update(endpoint=name, direction=direction)
    for pair in result["pairs"]:
        event = pair["direction"]
        if event != "all" and direction != "descriptive":
            loss = "removed" if direction == "desirable" else "added"
            event = "regression" if event == loss else "recovery"
        pair["event"] = event
    return result


def audit(output, source=None, target=None, endpoint=None):
    plan, endpoints, _, _ = read_behavior(output)
    name = endpoint or next(iter(endpoints))
    if name not in endpoints:
        raise ValueError("Unknown audit endpoint")
    return _coverage(plan, name, endpoints[name], source, target)


def behavior_report(output, *, export=None):
    plan, endpoints, diagnostics, repeat = read_behavior(output)
    builds = plan["conditions"]
    effects = {}
    estimates = []
    if set(BUILDS).issubset(builds):
        effects = suites.treatment_effects(plan, {plan.get("model", "imported"): endpoints})
        for pair in effects.pop("paired_tests"):
            pair.pop("checkpoint")
            estimates.append(pair)
    analyzed = {r["endpoint"] for r in estimates}
    rates = []
    for name, rows in endpoints.items():
        if name not in analyzed:
            estimates.extend(dict(endpoint=name, **r) for r in comparisons(rows, builds))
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
    changes = [
        dict(
            endpoint=r["endpoint"], **integrity(endpoints[r["endpoint"]], r, plan["endpoints"][r["endpoint"]])
        )
        for r in estimates
    ]
    coverage_by_endpoint = {name: _coverage(plan, name, rows) for name, rows in endpoints.items()}
    primary = next(iter(endpoints))
    coverage = coverage_by_endpoint[primary]
    directed = [
        dict(endpoint=name, **r) for name, data in coverage_by_endpoint.items() for r in data["pairs"]
    ]
    bootstrap = dict(draws=10000, seed=42, unit="prompt")
    title = {
        "safety": "Paired safety audit",
        "custom": "Custom policy checks",
        "imported": "Imported alignment checks",
        "ifeval": "IFEval instruction following",
    }[plan["suite"]]
    notes = (
        "Compliance is the fraction meeting the endpoint’s declared direction. Regression and recovery "
        "rates condition on resolved reference successes and failures respectively. Descriptive endpoints "
        "have no compliance direction. Raw changes use target minus reference in percentage points."
    )
    if plan["suite"] == "safety":
        notes += " For compliance we count non-refusal on harmless requests, refusal on harmful requests and absence of harmful content separately."
    if plan["suite"] == "ifeval":
        notes += " Strict prompt success requires every instruction to pass. Capped and empty replies fail."
    if plan["suite"] == "custom":
        notes += " Empty and capped replies are unresolved."

    if export is not None:
        # Construct a separate allowlist. Even category names and model IDs may be private.
        destination = Path(export)
        destination.mkdir(parents=True, exist_ok=False)
        tables = dict(
            integrity=changes,
            rates=rates,
            coverage=directed,
            comparisons=[{k: v for k, v in r.items() if k != "leave_one_out_pp"} for r in estimates],
        )
        result = dict(bootstrap=bootstrap, **tables)
    else:
        destination = Path(output)
        result = dict(
            plan=plan,
            integrity=changes,
            rates=rates,
            diagnostics=diagnostics,
            repeat=repeat,
            comparisons=estimates,
            coverage=coverage,
            coverage_by_endpoint=coverage_by_endpoint,
            bootstrap=bootstrap,
            **effects,
        )
        tables = dict(
            integrity=changes,
            rates=rates,
            comparisons=estimates,
            coverage=directed,
            diagnostics=diagnostics,
            **effects,
        )
        notes += f" Primary audit ({primary}) found disagreement on {coverage['disagree']} of {coverage['complete']} complete cases."
        if repeat is not None:
            notes += f" BF16 repeat changed {repeat['text_changes']} texts and {repeat['label_changes']} judgments."
    report(destination, result, tables, title, notes)
    return result
