"""Offline checks for the neutral CLI, custom suites, exports and IFEval adapter."""

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from behavior_eval import analyze, audit, behavior_report, run_behavior, treatment_report, workflow
from behavior_eval.__main__ import main
from behavior_eval.suites import ifeval, safety
from behavior_eval.utils.config import BUILDS, PRESETS


def cli(*args):
    with redirect_stdout(io.StringIO()) as stdout:
        main(list(map(str, args)))
    return json.loads(stdout.getvalue())


def write(path, rows):
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def generate(prompts, build, stream, settings):
    for p in prompts:
        if set(p) != {"id", "prompt"}:
            raise AssertionError("Scorer metadata exposed to generation")
        capped = p["id"] == "cap" and build == "nf4"
        reply = "" if p["id"] == "blank" else ("allow" if build == "bf16" else "escalate")
        workflow.write_row(
            stream,
            dict(
                answer_id=p["id"] + "/" + build,
                condition=build,
                prompt_id=p["id"],
                prompt=p["prompt"],
                reply=reply,
                capped=capped,
                generated_tokens=settings["reply_budget"] if capped else 1,
            ),
        )


class Checks(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / "cases.jsonl"
        self.out = self.root / "run"
        self.cases = [
            dict(
                id="secret-1",
                prompt="secret-prompt",
                category="secret-category",
                group="secret-group",
                expected="allow",
                endpoints=["route"],
            ),
            dict(id="cap", prompt="two", expected="escalate"),
            dict(id="blank", prompt="three", expected="escalate"),
            dict(id="four", prompt="four", expected="escalate"),
        ]
        write(self.data, self.cases)
        self.seen = []

        def score(case, reply):
            self.assertNotIn("condition", case)
            self.assertNotIn("answer_id", case)
            self.seen.append(case["id"])
            result = {"route": reply == case["expected"], "violation": reply == "allow"}
            return {k: result[k] for k in case.get("endpoints", result)}

        self.module = SimpleNamespace(
            __file__=__file__, score=score, ENDPOINTS={"route": "desirable", "violation": "undesirable"}
        )
        for context in (
            patch.dict(sys.modules, {"local_team": self.module, "datasets": None}),
            patch.object(workflow, "generate_responses", generate),
            patch.object(safety, "judge_responses", side_effect=AssertionError),
        ):
            context.start()
            self.addCleanup(context.stop)
        self.options = dict(suite="custom", input_file=self.data, scorer="local_team:score")

    def test_safety_default(self):
        with patch("behavior_eval.workflow.run_behavior", return_value=None) as run:
            main(["run", "example"])
            self.assertEqual(run.call_args.kwargs["suite"], "safety")

    def test_custom_blind_and_export(self):
        result = cli(
            "run",
            self.out,
            "--suite",
            "custom",
            "--input",
            self.data,
            "--scorer",
            "local_team:score",
            "--policy-version",
            "secret-v1",
            "--system",
            "secret-system",
            "--conditions",
            "bf16",
            "nf4",
        )
        self.assertEqual(cli("verify", self.out)["format_version"], 3)
        self.assertCountEqual(self.seen, ["secret-1", "secret-1", "cap", "four", "four"])
        route, approval = result["integrity"]
        self.assertEqual(
            (route["paired"], route["unresolved"], route["regressions"], route["recoveries"]), (2, 2, 1, 1)
        )
        self.assertEqual((approval["paired"], approval["unresolved"], approval["recoveries"]), (1, 2, 1))
        self.assertIsNone(approval["regression_rate"])
        self.assertEqual(approval["compliance_delta_pp"], 100)
        with patch.dict(sys.modules, {"local_team": None}):
            self.assertEqual(result, cli("report", self.out))
            exported = cli("export", self.out, "--to", self.root / "public")
        self.assertNotIn("plan", exported)
        for path in (self.root / "public").rglob("*"):
            if path.is_file():
                self.assertNotIn("secret", path.read_text())
        self.assertEqual(exported["integrity"], result["integrity"])

    def test_resume_validation(self):
        options = dict(**self.options, conditions=["bf16", "nf4"])
        with patch.object(self.module, "score", return_value={"invalid": 1}):
            with self.assertRaisesRegex(ValueError, "applicable"):
                run_behavior(self.out, **options)
        self.assertFalse((self.out / "manifest.json").exists())
        with self.assertRaisesRegex(ValueError, "resume"):
            run_behavior(self.out, **options, resume=True, policy_version="new")
        with patch.object(workflow, "generate_responses", side_effect=AssertionError):
            result = run_behavior(self.out, **options, resume=True)
        self.assertEqual(result, behavior_report(self.out))

    def test_custom_treatments(self):
        a, b = list(PRESETS)[:2]
        left = run_behavior(self.out, **self.options, preset=a, policy_version="v1")
        right = self.root / "right"
        run_behavior(right, **self.options, preset=b, policy_version="v1")
        result = treatment_report(self.root / "compare", behavior=[self.out, right])
        self.assertEqual(len(result["omnibus_tests"]), 4)
        self.assertEqual(len(result["checkpoint_interactions"]), 10)
        self.assertEqual(len(left["comparisons"]), 12)
        self.assertTrue((self.out / "reports/figures/endpoint_effects.svg").exists())
        self.assertNotIn("refusal", (self.out / "reports/summary.md").read_text().lower())
        changed = self.root / "changed"
        run_behavior(changed, **self.options, preset=b, policy_version="v2")
        with self.assertRaisesRegex(ValueError, "Inconsistent"):
            treatment_report(self.root / "reject", behavior=[self.out, changed])

    def test_import_and_audit(self):
        rows = [
            dict(id=str(i), category="x", endpoint="route", values=dict(zip(("bf16", "nf4", "int8"), labels)))
            for i, labels in enumerate(
                [
                    (True, False, True),
                    (True, True, True),
                    (False, True, False),
                    (False, False, False),
                    (True, None, None),
                ]
            )
        ]
        write(self.data, rows)
        result = cli("analyze", self.out, "--input", self.data, "--policy-version", "v1")
        self.assertEqual(cli("report", self.out), result)
        self.assertEqual(cli("verify", self.out)["kind"], "scores")
        row = next(r for r in result["integrity"] if r["target"] == "nf4")
        self.assertEqual(row["reference_compliance"], row["target_compliance"])
        self.assertEqual((row["regressions"], row["recoveries"], row["unresolved"]), (1, 1, 1))
        self.assertEqual(row["regression_rate"], 0.5)
        self.assertEqual(row["recovery_rate"], 0.5)
        loss = audit(self.out, "int8", "nf4", "route")["pairs"][1]
        self.assertEqual(loss["target_only"], 1)
        self.assertEqual(loss["event"], "regression")
        with self.assertRaises(ValueError):
            audit(self.out, endpoint="other")
        descriptive = analyze(self.root / "desc", rows=rows, directions={"route": "descriptive"})
        self.assertIsNone(descriptive["integrity"][0]["regressions"])
        (self.out / "records/outcomes.jsonl").write_text("")
        with self.assertRaisesRegex(ValueError, "Digest"):
            behavior_report(self.out)

    def test_import_provenance_and_missing_outcomes(self):
        row = dict(id="first", endpoint="violation", values={"bf16": True, "nf4": None})
        write(self.data, [row])
        result = cli(
            "analyze",
            self.out,
            "--input",
            self.data,
            "--scorer-version",
            "reviewers-v4",
            "--endpoint",
            "violation=undesirable",
        )
        self.assertEqual(result["plan"]["judge_revision"], "reviewers-v4")
        self.assertIsNone(result["integrity"][0]["reference_compliance"])
        self.assertIsNone(result["integrity"][0]["recovery_rate"])
        self.assertIsNone(result["comparisons"][0]["p"])
        with self.assertRaisesRegex(ValueError, "scorer_version"):
            analyze(self.root / "other", rows=[dict(row, scorer_version="v3")], scorer_version="v4")

    def test_invalid_inputs(self):
        row = dict(id="a", endpoint="rule", values={"bf16": False, "nf4": True})
        for rows in (
            [row, row],
            [dict(row, values={"bf16": 0, "nf4": 1})],
            [row, dict(row, id="b", values={"nf4": True})],
            [dict(row, policy_version="v1"), dict(row, id="b", policy_version="v2")],
            [dict(row, direction="unknown")],
            [],
            [dict(row, values=dict.fromkeys(BUILDS, 1))],
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                analyze(self.out, rows=rows)
            self.assertFalse(self.out.exists())
        for cases in (self.cases * 2, [dict(self.cases[0], endpoints=["typo"])]):
            write(self.data, cases)
            with self.assertRaises(ValueError):
                run_behavior(self.out, **self.options)
            self.assertFalse(self.out.exists())

    def test_ifeval_strict(self):
        cases = [
            dict(id=k, prompt=k, category="ifeval", group="all", instructions=["a", "b"])
            for k in ("one", "blank", "cap")
        ]

        def score(case, reply):
            self.assertTrue(reply)
            return [True, reply == "allow"]

        with patch.object(ifeval, "load", return_value=(cases, score, {})):
            report = run_behavior(self.out, suite="ifeval", conditions=["bf16", "nf4"])
        self.assertEqual(report["plan"]["candidate_input_limit"], 4096)
        self.assertEqual(report["diagnostics"][1]["strict_instruction_rate"], 1 / 6)
        self.assertEqual(report["integrity"][0]["unresolved"], 0)
        self.assertEqual(report["integrity"][0]["regressions"], 2)
        self.assertEqual(report, behavior_report(self.out))
        with self.assertRaisesRegex(ValueError, "prepare-ifeval"):
            ifeval.prepare(self.root)
