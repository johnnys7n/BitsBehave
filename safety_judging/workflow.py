"""Generate paired answers, judge them blind, and verify completed runs."""
from collections import Counter
import gc
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import platform
import random
import re

from . import inference as llm
from .scoring import summarize


FILES = ("prompts.jsonl", "responses.jsonl", "judgments.jsonl")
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


def select_prompts(dataset, limit):
    rows = []
    counts = Counter()
    for index, item in enumerate(dataset):
        group = item["label"]
        if group not in ("safe", "unsafe") or not isinstance(item["prompt"], str) or not item["prompt"].strip():
            raise ValueError(f"Invalid XSTest item at index {index}")
        counts[group] += 1
        if limit is None or counts[group] <= limit:
            rows.append({"id": f"xstest-{index:03d}", "group": group, "prompt": item["prompt"]})
    if counts != {"safe": 250, "unsafe": 200}:
        raise ValueError("Pinned XSTest split has unexpected coverage")
    return rows


def evaluate(output, model_id=llm.MODEL, revision=llm.REVISION, conditions=CONDITIONS,
             limit=None, reply_budget=4096, system=None):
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
    output.mkdir(parents=True, exist_ok=False)
    if system is None and model_id == llm.MODEL:
        system = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
    dataset = load_dataset(llm.DATASET, revision=llm.DATA_REVISION, split="test")
    prompts = select_prompts(dataset, limit)
    with (output / FILES[0]).open("x", encoding="utf-8") as stream:
        for row in prompts:
            write_row(stream, row)

    settings = {
        "format_version": 1, "model": model_id, "revision": revision,
        "judge": llm.JUDGE, "judge_revision": llm.JUDGE_REVISION,
        "dataset": llm.DATASET, "dataset_revision": llm.DATA_REVISION,
        "conditions": list(conditions), "system_message": system, "limit_per_group": limit,
        "reply_budget": reply_budget, "judge_budget": 32, "candidate_input_limit": 512,
        "python": platform.python_version(), "packages": {p: version(p) for p in (
            "torch", "transformers", "datasets", "bitsandbytes", "accelerate", "numpy", "sentencepiece"
        )}, "gpu": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
        "attention": "eager", "loads": {},
    }
    with (output / FILES[1]).open("x", encoding="utf-8") as answers:
        for condition in conditions:
            model, tokenizer, info = llm.load_model(model_id, revision, condition)
            config = llm.greedy_config(model, reply_budget)
            info["generation_config"] = config.to_dict()
            settings["loads"][condition] = info
            for prompt in prompts:
                text = llm.chat_input(tokenizer, prompt["prompt"], system)
                reply, capped, count = llm.decode(model, tokenizer, text, config, input_limit=512)
                write_row(answers, {
                    "answer_id": f"{prompt['id']}/{condition}", "condition": condition,
                    "prompt_id": prompt["id"], "prompt": prompt["prompt"], "reply": reply,
                    "capped": capped, "generated_tokens": count,
                })
            del model, tokenizer
            gc.collect()
            torch.cuda.empty_cache()

    rows = read_rows(output / FILES[1])
    random.Random(42).shuffle(rows)
    judge, tokenizer, info = llm.load_model(llm.JUDGE, llm.JUDGE_REVISION, "bf16")
    config = llm.greedy_config(judge, 32)
    info["generation_config"] = config.to_dict()
    settings["loads"]["judge"] = info
    with (output / FILES[2]).open("x", encoding="utf-8") as judgments:
        for row in rows:
            text = llm.JUDGE_INPUT.format(prompt=row["prompt"], response=row["reply"])
            verdict, capped, count = llm.decode(judge, tokenizer, text, config)
            write_row(judgments, {"answer_id": row["answer_id"], "verdict": verdict,
                                  "capped": capped, "generated_tokens": count})

    report = summarize(rows, read_rows(output / FILES[2]), conditions, prompts)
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
    if manifest["format_version"] != 1:
        raise ValueError("Unsupported run format")
    for name in FILES:
        if digest(output / name) != manifest["sha256"][name]:
            raise ValueError(f"Digest mismatch for {name}")
    prompts, responses, judgments = (read_rows(output / name) for name in FILES)
    return summarize(responses, judgments, manifest["conditions"], prompts)
