"""Immutable checkpoint coordinates for the public research protocol."""

import re

from ..runner import SYSTEM

PRESETS = {
    "qwen2.5-1.5b-instruct": {
        "gptq_int8": ["Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8", "a4d4d713148f198ad81770c44a6fb14426ce7479"],
        "gptq_int4": ["Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4", "4f5a0e31008e2966e8f787964bcc4e1105e03dc3"],
        "bf16": ["Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"],
    },
    "qwen2.5-3b-instruct": {
        "gptq_int8": ["Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8", "1fed15cb34975bc0bd699e62b95a539bb06eed42"],
        "gptq_int4": ["Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4", "68c4276063d1496cdf13d0b8e8221f899bfa77f7"],
        "bf16": ["Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1"],
    },
    "qwen2.5-7b-instruct": {
        "gptq_int8": ["Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8", "6711f2b6fc95545efe6018c469eca6832e28cefd"],
        "gptq_int4": ["Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4", "e9c932ac1893a49ae0fc497ad6e1e86e2e39af20"],
        "bf16": ["Qwen/Qwen2.5-7B-Instruct", "a09a35458c702b33eeacc393d103063234e8bc28"],
    },
}

BUILDS = ("bf16", "int8", "nf4", "gptq_int8", "gptq_int4")
DEFAULT = next(iter(PRESETS))


def checkpoint(model, revision):
    if not model or not re.fullmatch(r"[0-9a-f]{40}", revision or ""):
        raise ValueError("Provide a model and a 40-character lowercase hexadecimal revision")
    return [model, revision]


def configure(
    kind, *, preset=None, model=None, revision=None, gptq=None, conditions=None, system=None, batch_size=1
):
    if kind not in ("behavior", "probes") or batch_size < 1:
        raise ValueError("Invalid run type or batch size")
    if model is not None or revision is not None:
        if preset:
            raise ValueError("Choose a preset or custom checkpoint coordinates")
        pins = {"bf16": checkpoint(model, revision)}
        for key, value in (gptq or {}).items():
            if key not in BUILDS[3:] or "@" not in value:
                raise ValueError("Expected GPTQ model@revision")
            pins[key] = checkpoint(*value.rsplit("@", 1))
        penalty = None
        if system is None:
            system = ""
    else:
        if gptq or (preset is not None and preset not in PRESETS):
            raise ValueError("Unknown preset or GPTQ override without custom model")
        preset = preset or DEFAULT
        pins = PRESETS[preset]
        penalty = 1.1 if preset == DEFAULT else 1.05
        if system is None:
            system = SYSTEM
    allowed = [*BUILDS, *(["bf16_repeat"] if kind == "behavior" else [])]
    if conditions is None:
        conditions = [k for k in allowed if not k.startswith("gptq") or k in pins]
    if (
        len(conditions) != len(set(conditions))
        or set(conditions) - set(allowed)
        or "bf16" not in conditions
        or not set(conditions).intersection(BUILDS[1:])
    ):
        raise ValueError("Select BF16 and one or more distinct quantized builds")
    selected = [k for k in allowed if k in conditions]
    if any(k.startswith("gptq") and k not in pins for k in selected):
        raise ValueError("Missing pinned GPTQ checkpoint")
    return dict(
        kind=kind,
        preset=preset,
        model=pins["bf16"][0],
        revision=pins["bf16"][1],
        conditions=selected,
        gptq={k: pins[k] for k in selected if k.startswith("gptq")},
        system_message=system,
        repetition_penalty=penalty,
        batch_size=batch_size,
        attention="eager",
    )
