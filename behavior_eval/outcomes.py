"""Validate private pre-scored cases and persist only the paired outcomes."""

from pathlib import Path

from .analysis.behavior import validate
from .suites import INCOMPLETE, definitions, identifier, policy
from .utils.artifacts import fingerprint
from .utils.config import BUILDS
from .utils.records import digest, read_rows


def prepare_scores(input_file=None, *, rows=None, directions=None, policy_version=None, scorer_version=None):
    if (input_file is None) == (rows is None):
        raise ValueError("Provide either input_file or rows")
    data = read_rows(Path(input_file)) if input_file is not None else list(rows)
    if not data or any(not isinstance(r, dict) or not isinstance(r.get("values"), dict) for r in data):
        raise ValueError("Expected scored cases with values by build")
    conditions = [k for k in (*BUILDS, "bf16_repeat") if k in data[0]["values"]]
    if "bf16" not in conditions or not set(conditions).intersection(BUILDS[1:]):
        raise ValueError("Include bf16 and at least one quantized build")
    records = []
    endpoints = {}
    for row in data:
        name = identifier(row.get("endpoint"))
        direction = row.get("direction", (directions or {}).get(name, "desirable"))
        if endpoints.setdefault(name, direction) != direction:
            raise ValueError("Inconsistent endpoint direction")
        records.append(
            dict(
                id=row.get("id"), category=row.get("category", "unknown"), endpoint=name, values=row["values"]
            )
        )
    if directions is not None and definitions(directions) != endpoints:
        raise ValueError("Endpoint definitions must match the scored cases")
    plan = dict(
        kind="scores",
        suite="imported",
        suite_version=1,
        conditions=conditions,
        policy_version=policy(data, policy_version),
        endpoints=definitions(endpoints),
        dataset="local",
        dataset_revision=digest(Path(input_file)) if input_file else fingerprint(data),
        sample=fingerprint(records),
        incomplete=INCOMPLETE["imported"],
        judge="external",
        judge_revision=policy(data, scorer_version, field="scorer_version"),
    )
    group_scores(records, plan)
    return plan, records


def group_scores(records, plan):
    if fingerprint(records) != plan["sample"]:
        raise ValueError("Unexpected outcome inventory")
    grouped = {name: [] for name in definitions(plan["endpoints"])}
    categories = {}
    for row in records:
        if set(row["values"]) != set(plan["conditions"]):
            raise ValueError("Inconsistent or unsupported builds. Use null for unresolved labels.")
        if not isinstance(row["id"], str) or not isinstance(row["category"], str):
            raise ValueError("Expected string ID and category")
        if categories.setdefault(row["id"], row["category"]) != row["category"]:
            raise ValueError("Inconsistent case categories")
        grouped[row["endpoint"]].append(row)
    for rows in grouped.values():
        validate(rows, plan["conditions"])
    return grouped
