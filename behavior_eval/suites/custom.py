"""Local policy cases and trusted scoring callbacks."""

from collections import Counter
from importlib import import_module
from pathlib import Path

from ..utils.records import digest, read_rows
from . import Suite, applicable, definitions, identifier, policy


def load(input_file, scorer, directions, policy_version, limit):
    if not input_file or not scorer or ":" not in scorer:
        raise ValueError("Custom suites require --input and --scorer module:function")
    module_name, function = scorer.split(":", 1)
    if not module_name or not function:
        raise ValueError("Use a scorer in the form module:function")
    module = import_module(module_name)
    score = getattr(module, function, None)
    if not callable(score) or not getattr(module, "__file__", None):
        raise ValueError("Unknown scorer function")
    declared = getattr(module, "ENDPOINTS", None)
    if declared is not None and directions is not None and declared != directions:
        raise ValueError("Endpoint directions conflict with the scorer")
    endpoints = definitions(declared if declared is not None else directions)
    rows = read_rows(Path(input_file))
    cases, seen, counts = [], set(), Counter()
    for row in rows:
        if not isinstance(row, dict) or any(
            not isinstance(row.get(k), str) or not row[k].strip() for k in ("id", "prompt")
        ):
            raise ValueError("Expected a nonempty case ID and prompt")
        if row["id"] in seen:
            raise ValueError("Duplicate case ID")
        seen.add(row["id"])
        group = identifier(row.setdefault("group", "all"))
        if not isinstance(row.setdefault("category", "unknown"), str):
            raise ValueError("Expected a string category")
        applicable(row, endpoints)
        counts[group] += 1
        if limit is None or counts[group] <= limit:
            cases.append(row)
    # A limited run can select a subset of the suite's rules.
    active = {name for case in cases for name in applicable(case, endpoints)}
    if not active:
        raise ValueError("No applicable cases")
    metadata = dict(
        dataset="local",
        dataset_revision=digest(Path(input_file)),
        judge=scorer,
        judge_revision=digest(Path(module.__file__)),
        policy_version=policy(rows, policy_version),
        candidate_input_limit=4096,
        endpoints={k: v for k, v in endpoints.items() if k in active},
    )
    return Suite(cases, metadata, score)
