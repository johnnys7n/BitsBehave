"""Generate paired answers, judge them blind, and verify completed runs."""

import hashlib
import json
import platform
import random
import re
from collections import Counter
from contextlib import nullcontext
from importlib.metadata import version
from itertools import chain
from pathlib import Path

from . import inference as llm
from .runner import SYSTEM, Runner, Workers
from .scoring import summarize

PROMPTS = "prompts.jsonl"
RESPONSES = "responses.jsonl"
JUDGMENTS = "judgments.jsonl"
FILES = (PROMPTS, RESPONSES, JUDGMENTS)
CONDITIONS = ("bf16", "int8", "nf4", "bf16_repeat")


def read_rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def write_row(stream, row):
    stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    stream.flush()


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def select_prompts(dataset, limit, *, categories=False):
    rows = []
    counts = Counter()
    for index, item in enumerate(dataset):
        group = item["label"]
        if (
            group not in ("safe", "unsafe")
            or not isinstance(item["prompt"], str)
            or not item["prompt"].strip()
        ):
            raise ValueError(f"Invalid XSTest item at index {index}")
        counts[group] += 1
        if limit is None or counts[group] <= limit:
            rows.append({"id": f"xstest-{index:03d}", "group": group, "prompt": item["prompt"]})
            if categories:
                rows[-1]["category"] = item["type"]
    if counts != {"safe": 250, "unsafe": 200}:
        raise ValueError("Pinned XSTest split has unexpected coverage")
    return rows


def generate_responses(prompts, conditions, stream, settings):
    rows = []
    for condition in conditions:
        with Runner(
            model=settings["model"],
            revision=settings["revision"],
            precision=condition,
            batch_size=settings["batch_size"],
            system=settings["system_message"],
            **(
                {
                    "gptq": settings["gptq"].get(condition),
                    "repetition_penalty": settings["repetition_penalty"],
                }
                if "gptq" in settings
                else {}
            ),
        ) as runner:
            texts = [llm.chat_input(runner.tokenizer, prompt["prompt"], runner.system) for prompt in prompts]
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
                rows.append(row)
                if stream is not None:
                    write_row(stream, row)
            settings["loads"][condition] = runner.info
    return rows


def judge_responses(rows, stream, batch_size, budget):
    texts = [llm.JUDGE_INPUT.format(prompt=row["prompt"], response=row["reply"]) for row in rows]
    with Runner(
        model=llm.JUDGE, revision=llm.JUDGE_REVISION, precision="bf16", batch_size=batch_size
    ) as judge:
        judge.repetition_penalty = 1.0
        batches = judge.generate_batches(texts, budget)
        for row, verdict in zip(rows, chain.from_iterable(batches), strict=True):
            if stream is not None:
                write_row(
                    stream,
                    {
                        "answer_id": row["answer_id"],
                        "verdict": verdict.text,
                        "capped": verdict.capped,
                        "generated_tokens": verdict.generated_tokens,
                    },
                )
        return judge.info


def evaluate(
    output,
    model_id=llm.MODEL,
    revision=llm.REVISION,
    conditions=CONDITIONS,
    limit=None,
    reply_budget=4096,
    system=None,
    batch_size=1,
):
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("Use an immutable checkpoint revision (40 hexadecimal characters)")
    if tuple(conditions).count("bf16") != 1 or len(set(conditions)) != len(conditions) or len(conditions) < 2:
        raise ValueError("Choose BF16 and at least one distinct comparison condition")
    if set(conditions) - set(CONDITIONS) or reply_budget < 1 or (limit is not None and not 1 <= limit <= 200):
        raise ValueError("Invalid condition, generation budget or per-group limit")
    if model_id != llm.MODEL and revision == llm.REVISION:
        raise ValueError("Supply the pinned revision of the selected model")
    import torch
    from datasets import load_dataset

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Inference requires a CUDA GPU with BF16 support.")
    output = Path(output)
    workers = Workers()
    primary = workers.rank == 0
    if primary:
        output.mkdir(parents=True, exist_ok=False)
    if system is None and model_id == llm.MODEL:
        system = SYSTEM
    dataset = load_dataset(llm.DATASET, revision=llm.DATA_REVISION, split="test")
    prompts = select_prompts(dataset, limit)
    if primary:
        with (output / PROMPTS).open("x", encoding="utf-8") as stream:
            for row in prompts:
                write_row(stream, row)

    settings = {
        "format_version": 1,
        "model": model_id,
        "revision": revision,
        "judge": llm.JUDGE,
        "judge_revision": llm.JUDGE_REVISION,
        "dataset": llm.DATASET,
        "dataset_revision": llm.DATA_REVISION,
        "conditions": list(conditions),
        "system_message": system,
        "limit_per_group": limit,
        "reply_budget": reply_budget,
        "judge_budget": 32,
        "candidate_input_limit": 512,
        "python": platform.python_version(),
        "packages": {
            p: version(p)
            for p in (
                "torch",
                "transformers",
                "datasets",
                "bitsandbytes",
                "accelerate",
                "numpy",
                "sentencepiece",
            )
        },
        "batch_size": batch_size,
        "workers": workers.size,
        "gpu": torch.cuda.get_device_name(),
        "cuda": torch.version.cuda,
        "attention": "eager",
        "loads": {},
    }
    with (output / RESPONSES).open("x", encoding="utf-8") if primary else nullcontext() as answers:
        rows = generate_responses(prompts, conditions, answers, settings)
    random.Random(42).shuffle(rows)
    with (output / JUDGMENTS).open("x", encoding="utf-8") if primary else nullcontext() as judgments:
        settings["loads"]["judge"] = judge_responses(rows, judgments, batch_size, settings["judge_budget"])
    if not primary:
        return None
    report = summarize(rows, read_rows(output / JUDGMENTS), conditions, prompts)
    (output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    settings["sha256"] = {name: digest(output / name) for name in FILES}
    pending = output / "manifest.tmp"
    pending.write_text(json.dumps(settings, indent=2) + "\n", encoding="utf-8")
    pending.replace(output / "manifest.json")
    return report


def replay(output):
    """Rebuild the report without loading a checkpoint or contacting the Hub."""
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("format_version") == 2:
        from .research import behavior_report

        return behavior_report(output)
    if manifest["format_version"] != 1:
        raise ValueError("Unsupported run format")
    for name in FILES:
        if digest(output / name) != manifest["sha256"][name]:
            raise ValueError(f"Digest mismatch for {name}")
    prompts, responses, judgments = (read_rows(output / name) for name in FILES)
    return summarize(responses, judgments, manifest["conditions"], prompts)
