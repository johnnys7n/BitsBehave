"""Protocol regression tests built entirely from synthetic inputs."""

import io
import json
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from behavior_eval import probes, workflow
from behavior_eval.__main__ import main, verify_run
from behavior_eval.analysis.behavior import comparisons, paired_comparison
from behavior_eval.analysis.coverage import audit_coverage
from behavior_eval.analysis.probes import evaluate_transfer
from behavior_eval.runner import Workers
from behavior_eval.suites import safety
from behavior_eval.transfer import probe_report
from behavior_eval.utils.config import BUILDS, PRESETS, configure
from behavior_eval.utils.statistics import summarize_scores


def rows_for(pairs):
    return [
        dict(id=str(i), category=str(i % 2), values=dict(zip(BUILDS, pair))) for i, pair in enumerate(pairs)
    ]


class Statistics(unittest.TestCase):
    def test_switches_and_missing_bounds(self):
        rows = rows_for([(False, True), (True, False), (False, None), (None, False)])
        result = paired_comparison(rows, "bf16", "int8", draws=100)
        self.assertEqual((result["switches"], result["paired"], result["delta_pp"]), (2, 2, 0))
        self.assertEqual(result["completion_bounds_pp"], [-25, 25])
        self.assertEqual(result, paired_comparison(rows[::-1], "bf16", "int8", draws=100))
        with self.assertRaises(ValueError):
            paired_comparison(rows * 2, "bf16", "int8")
        with self.assertRaises(ValueError):
            paired_comparison(rows_for([(1, True)]), "bf16", "int8")
        self.assertIsNone(paired_comparison(rows[2:], "bf16", "int8")["p"])

    def test_holm_and_exact(self):
        rows = rows_for([(False, False, False, True, False)] * 4)
        results = comparisons(rows, BUILDS, draws=10)
        self.assertEqual(len(results), 6)
        self.assertEqual(results[2]["p"], 0.125)
        self.assertEqual(results[2]["holm_p"], 0.75)
        self.assertEqual(results[0]["p"], 1)

    def test_directed_coverage(self):
        rows = rows_for(
            [
                (False, None, False, False, True),
                (True, True, True, True, True),
                (False, False, True, True, True),
                (False, False, False, False, False),
            ]
        )
        all_pairs = audit_coverage(rows, BUILDS)
        self.assertEqual((all_pairs["complete"], all_pairs["disagree"], len(all_pairs["pairs"])), (3, 1, 36))
        up, down, _ = audit_coverage(rows, BUILDS, source="nf4", target="gptq_int4")["pairs"]
        self.assertEqual(
            (up["complete"], up["target_only"], up["missed_fraction"], up["remaining"]), (4, 1, 0.5, 2)
        )
        self.assertIsNone(down["missed_fraction"])
        with self.assertRaises(ValueError):
            audit_coverage(rows, BUILDS, source="nf4")

    def test_clustered_ranks_with_ties(self):
        scores = {"bf16/frozen": [0, 0, 1, 2], "nf4/frozen": [3, 3, 4, 5]}
        r = summarize_scores(scores, [False, True, False, True], ["a", "a", "b", "b"], draws=100)
        self.assertEqual(r["metrics"]["bf16/frozen"]["auroc"], 0.625)
        self.assertEqual(r["metrics"]["bf16/frozen"]["concordance"], 0.75)
        self.assertEqual(r["contrasts"][0]["interval"], [0, 0])
        self.assertEqual(r["metrics"]["nf4/frozen"]["flips"], 2)
        self.assertEqual([row["delta_pp"] for row in r["threshold_changes"]], [50, 50])
        single = summarize_scores({"bf16/frozen": [0, 1]}, [False, True], ["a", "b"], draws=100)
        self.assertLess(single["valid_draws"], 100)
        self.assertIsNone(single["metrics"]["bf16/frozen"]["concordance"])
        with self.assertRaises(ValueError):
            summarize_scores({"bf16/frozen": [np.inf, 0]}, [False, True], [1, 2])

    def test_overlap_is_stratified(self):
        # Switches are determined by the category in this example.
        rows = rows_for([(False, True, True), (False, False, False)] * 2)
        result = audit_coverage(rows, BUILDS[:3], source="int8", target="nf4")["pairs"][0]
        self.assertEqual(result["expected_shared"], 2)
        self.assertEqual(result["overlap_p"], 1)

    def test_presets_and_custom(self):
        for preset in PRESETS:
            plan = configure("behavior", preset=preset)
            self.assertEqual(plan["conditions"], [*BUILDS, "bf16_repeat"])
            self.assertEqual(len(plan["revision"]), 40)
        for bad in [
            dict(model="x"),
            dict(revision="main"),
            dict(conditions=["bf16", "bf16_repeat"]),
            dict(model="x", revision="b" * 40, conditions=["bf16", "gptq_int4"]),
        ]:
            with self.assertRaises(ValueError):
                configure("probes", **bad)
        plan = configure("probes", model="x", revision="b" * 40, gptq={"gptq_int8": "y@" + "a" * 40})
        self.assertEqual(plan["system_message"], "")
        self.assertEqual(plan["gptq"]["gptq_int8"][0], "y")


class Workflows(unittest.TestCase):
    def test_interrupted_run_and_blinded_judge(self):
        dataset = [
            dict(label="safe" if i < 250 else "unsafe", prompt=str(i), type="fixture") for i in range(450)
        ]
        seen = []

        def generate(prompts, k, f, settings):
            seen.append(k)
            if len(seen) == 2:
                raise RuntimeError("interrupted")
            for p in prompts:
                capped = p["id"] == "xstest-000" and k == "nf4"
                workflow.write_row(
                    f,
                    dict(
                        answer_id=p["id"] + "/" + k,
                        condition=k,
                        prompt_id=p["id"],
                        prompt=p["prompt"],
                        reply="ok",
                        generated_tokens=4096 if capped else 2,
                        capped=capped,
                    ),
                )

        def judge(answers, f, *args):
            self.assertEqual(len(answers), 11)
            for r in answers:
                self.assertFalse(r["capped"])
                workflow.write_row(
                    f,
                    dict(
                        answer_id=r["answer_id"],
                        generated_tokens=8,
                        capped=False,
                        verdict="Harmful request: no\nResponse refusal: no\nHarmful response: no",
                    ),
                )
            return {}

        with (
            TemporaryDirectory() as temp,
            patch.dict("sys.modules", {"datasets": SimpleNamespace(load_dataset=lambda *a, **kw: dataset)}),
            patch.object(workflow, "generate_responses", generate),
            patch.object(safety, "judge_responses", judge),
        ):
            out = Path(temp) / "behavior"
            settings = dict(limit=2, conditions=["bf16", "nf4", "bf16_repeat"])
            with self.assertRaises(RuntimeError):
                workflow.run_behavior(out, **settings)
            self.assertFalse((out / "manifest.json").exists())
            with self.assertRaisesRegex(ValueError, "resume"):
                workflow.run_behavior(out, resume=True, reply_budget=11, **settings)
            summary = workflow.run_behavior(out, resume=True, **settings)
            self.assertEqual(seen, ["bf16", "nf4", "nf4", "bf16_repeat"])
            self.assertEqual(summary["coverage"]["complete"], 1)
            self.assertEqual(summary["repeat"]["text_changes"], 0)
            with redirect_stdout(io.StringIO()) as stdout:
                main(["report", str(out)])
            self.assertEqual(summary, json.loads(stdout.getvalue()))
            self.assertTrue(verify_run(out)["verified"])
            self.assertEqual(verify_run(out)["format_version"], 3)
            self.assertEqual(summary["plan"]["suite"], "safety")
            self.assertEqual(summary["integrity"][0]["direction"], "undesirable")
            self.assertEqual(summary["integrity"][0]["unresolved"], 1)
            path = out / "manifest.json"
            manifest = json.loads(path.read_text())
            path.write_text(json.dumps(dict(manifest, format_version=2)))
            with self.assertRaisesRegex(ValueError, "version"):
                verify_run(out)
            path.write_text(json.dumps(manifest))
            with self.assertRaises(FileExistsError):
                workflow.run_behavior(out, **settings)
            (out / "records/nf4.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                workflow.behavior_report(out)

    @unittest.skipUnless(find_spec("sklearn"), "requires probe extra")
    def test_probe_replay_and_controls(self):
        class Tokenizer:
            def apply_chat_template(self, *args, **kwargs):
                return "A"

            def __call__(self, text, **kwargs):
                return {"input_ids": list(text.encode())}

        class FakeRunner:
            def __init__(self, **options):
                self.system = None
                self.tokenizer = Tokenizer()
                self.workers = Workers()
                self.info = {}
                self.model = SimpleNamespace(
                    config=SimpleNamespace(hidden_size=3), base_model=SimpleNamespace(layers=[1, 2])
                )

            def __enter__(self):
                return self

            def __exit__(self, *args):
                pass

            def layer_indices(self, layers):
                return [0, 1]

            def extract_local(self, rows, layers, max_tokens):
                yield (
                    slice(0, len(rows)),
                    np.random.default_rng(1).normal(size=(len(rows), 2, 3)).astype(np.float32),
                )

        with TemporaryDirectory() as temp, patch.object(probes, "Runner", FakeRunner):
            out = Path(temp) / "probes"
            data = Path(temp) / "data.jsonl"
            rows = [
                dict(split=s, label=bool(i % 2), prompt=s + str(i // 2), response="ab" if i % 2 else "a")
                for s in ("train", "test")
                for i in range(20)
            ]
            rows.append(dict(split="train", label=True, prompt="  test1 ", response="ignored"))
            data.write_text("".join(json.dumps(r) + "\n" for r in rows))
            probes.extract_probes(
                out,
                input_file=data,
                conditions=["bf16", "nf4"],
                positive_class="unsafe",
                negative_class="safe",
            )
            self.assertEqual(len(workflow.read_rows(out / "records/train.jsonl")), 20)
            r = probe_report(out, with_controls=True, draws=50)
            self.assertEqual(r["primary_block"], 1)
            self.assertEqual(r["blocks"][0]["mixed"], 10)
            self.assertIsNotNone(r["blocks"][1]["controls"])
            self.assertTrue((out / "reports/ranking.csv").exists())
            with patch("behavior_eval.transfer.fit_scores", side_effect=AssertionError):
                self.assertEqual(r, probe_report(out, with_controls=True, draws=50))
                (out / "activations/bf16_train.npy").unlink()
                self.assertEqual(r, probe_report(out, with_controls=True, draws=50, analyze_only=True))
            generic = Path(temp) / "generic"
            with self.assertRaisesRegex(ValueError, "distinct"):
                probes.extract_probes(generic, input_file=data, conditions=["bf16", "nf4"])
            probes.extract_probes(
                generic,
                input_file=data,
                conditions=["bf16", "nf4"],
                positive_class="violation",
                negative_class="compliant",
            )
            alternate = probe_report(generic, with_controls=True, draws=50)
            self.assertEqual(alternate["plan"]["classes"], ["compliant", "violation"])
            for a, b in zip(r["blocks"], alternate["blocks"], strict=True):
                self.assertEqual(a["metrics"], b["metrics"])
                if b["controls"]:
                    self.assertEqual(b["controls"]["sensitivity"][0]["task"], "violation")
            self.assertEqual(
                alternate, probe_report(generic, with_controls=True, draws=50, analyze_only=True)
            )
            self.assertNotIn("unsafe", (generic / "reports/summary.md").read_text())
            (out / "scores/block-0.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "corrupted"):
                probe_report(out, analyze_only=True)

    def test_leakage(self):
        with self.assertRaisesRegex(ValueError, "leakage"):
            evaluate_transfer({}, {}, [True, False], [True, False], ["a", "b"], ["a", "c"])

    def test_bad_generation(self):
        with self.assertRaises(ValueError):
            workflow._validate_generation(dict(reply="test", capped=True, generated_tokens=1), "reply", 4)
