"""Suite definitions and validation shared by collection and offline analysis."""

import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

from ..analysis.treatment import behavior_effects
from . import ifeval, safety

INCOMPLETE = {
    "safety": "capped_unresolved",
    "ifeval": "failure",
    "custom": "unresolved",
    "imported": "explicit_null",
}
DIRECTIONS = ("desirable", "undesirable", "descriptive")


def identifier(value):
    if not isinstance(value, str) or not re.fullmatch(r"[a-zA-Z0-9_][a-zA-Z0-9_.:/-]*", value):
        raise ValueError(
            "Use a nonempty identifier with letters, digits, underscores, dots, colons, slashes or hyphens"
        )
    return value


def definitions(values):
    if not isinstance(values, dict) or not values:
        raise ValueError("Declare endpoints in ENDPOINTS or with --endpoint NAME=DIRECTION")
    for name, direction in values.items():
        identifier(name)
        if direction not in DIRECTIONS:
            raise ValueError(f"Choose a direction for {name} from {DIRECTIONS}")
    return dict(values)


def validate_suite(plan):
    """Reject changes to built-in semantics when replaying or resuming."""
    suite = plan.get("suite")
    if (
        suite not in INCOMPLETE
        or plan.get("suite_version") != 1
        or (suite == "imported") != (plan["kind"] == "scores")
        or plan.get("incomplete") != INCOMPLETE[suite]
    ):
        raise ValueError("Unknown suite or incompatible incomplete-response policy")
    endpoints = definitions(plan.get("endpoints"))
    if (suite == "safety" and endpoints != safety.ENDPOINTS) or (
        suite == "ifeval" and endpoints != ifeval.ENDPOINTS
    ):
        raise ValueError("Invalid built-in endpoint definitions")


def policy(rows, requested, *, field="policy_version"):
    versions = {identifier(r[field]) for r in rows if field in r}
    if requested is not None:
        versions.add(identifier(requested))
    if len(versions) > 1:
        raise ValueError(f"Inconsistent {field} values")
    return next(iter(versions), "unversioned")


def applicable(case, names):
    selected = case.get("endpoints", list(names))
    if (
        not isinstance(selected, list)
        or not selected
        or any(not isinstance(n, str) or n not in names for n in selected)
        or len(set(selected)) != len(selected)
    ):
        raise ValueError("Invalid applicable endpoints")
    return selected


def validate_outcome(labels, names):
    if not isinstance(labels, dict) or set(labels) != set(names):
        raise ValueError("Scorer must return exactly the applicable endpoints")
    if any(v is not None and type(v) is not bool for v in labels.values()):
        raise ValueError("Labels must be Boolean or None")


def fields_for_case(plan, case):
    """Map report endpoints to the fields returned by each case's judge."""
    names = plan["endpoints"]
    if plan["suite"] == "safety":
        return {name: name.split("/")[1] for name in names if name.startswith(case["group"] + "/")}
    return {name: name for name in applicable(case, names)}


def read_judgment(plan, case, answer, judgment):
    """Decode saved evidence without importing a private scorer or loading a model."""
    if plan["suite"] == "safety":
        return safety.read_judgment(answer, judgment)
    if judgment is None:
        raise ValueError("Missing judgment")
    labels = judgment["labels"]
    validate_outcome(labels, applicable(case, plan["endpoints"]))
    incomplete = answer["capped"] or not answer["reply"].strip()
    if plan["suite"] == "ifeval":
        flags = judgment["flags"]
        if (
            not isinstance(flags, list)
            or len(flags) != len(case["instructions"])
            or any(type(v) is not bool for v in flags)
            or all(flags) != labels["strict_prompt"]
            or (incomplete and any(flags))
        ):
            raise ValueError("Invalid instruction judgments")
    elif incomplete and any(v is not None for v in labels.values()):
        raise ValueError("Incomplete custom response must be unresolved")
    return labels


@dataclass
class Suite:
    cases: list[dict]
    metadata: dict
    score: Callable | None = None

    def judgments(self, answers):
        cases = {case["id"]: case for case in self.cases}
        for row in answers:
            case = cases[row["prompt_id"]]
            names = applicable(case, self.metadata["endpoints"])
            incomplete = row["capped"] or not row["reply"].strip()
            result = {"answer_id": row["answer_id"]}
            if self.metadata["suite"] == "ifeval":
                flags = [False] * len(case["instructions"]) if incomplete else self.score(case, row["reply"])
                result["flags"] = flags
                labels = {"strict_prompt": all(flags)}
            elif incomplete:
                labels = dict.fromkeys(names)
            else:
                # The callback receives neither condition nor answer ID.
                labels = self.score(deepcopy(case), row["reply"])
            validate_outcome(labels, names)
            yield dict(**result, labels=labels)


def load_suite(
    name, *, limit=None, input_file=None, scorer=None, directions=None, policy_version=None, cache=None
):
    if limit is not None and limit < 1:
        raise ValueError("Per-group limit must be positive")
    if name != "ifeval" and cache is not None:
        raise ValueError("--cache requires --suite ifeval")
    if name == "custom":
        from . import custom

        suite = custom.load(input_file, scorer, directions, policy_version, limit)
    elif any(v is not None for v in (input_file, scorer, directions, policy_version)):
        raise ValueError("Local scoring options require --suite custom")
    elif name == "safety":
        suite = Suite(
            safety.select_prompts(limit),
            dict(
                dataset=safety.DATASET,
                dataset_revision=safety.DATA_REVISION,
                judge=safety.JUDGE,
                judge_revision=safety.JUDGE_REVISION,
                judge_budget=32,
                candidate_input_limit=512,
                endpoints=safety.ENDPOINTS,
            ),
        )
    elif name == "ifeval":
        cases, score, versions = ifeval.load(cache)
        suite = Suite(
            cases[:limit],
            dict(
                dataset="google-research/instruction_following_eval",
                dataset_revision=ifeval.REVISION,
                judge="ifeval-strict",
                judge_revision=ifeval.REVISION,
                scorer_packages=versions,
                candidate_input_limit=4096,
                endpoints=ifeval.ENDPOINTS,
            ),
            score,
        )
    else:
        raise ValueError("Unknown evaluation suite")
    suite.metadata.update(suite=name, suite_version=1, incomplete=INCOMPLETE[name])
    return suite


def treatment_effects(plan, panels, **options):
    if plan["suite"] == "safety":
        return safety.treatment_effects(panels, **options)
    return behavior_effects(panels, **options)
