"""Numerical checks and offline integration with synthetic matched runs."""

import io
import json
import unittest
import xml.etree.ElementTree as ET
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from behavior_eval.__main__ import main
from behavior_eval.analysis.probe_effects import probe_effects
from behavior_eval.analysis.treatment import behavior_effects, bootstrap_bands
from behavior_eval.suites import safety
from behavior_eval.transfer import probe_report
from behavior_eval.treatment import treatment_report
from behavior_eval.utils.artifacts import expected, fingerprint, save
from behavior_eval.utils.config import BUILDS, PRESETS, configure
from behavior_eval.utils.effect_figures import _recovery_summary
from behavior_eval.utils.records import digest
from behavior_eval.workflow import behavior_report

PRESET_A, PRESET_B, _ = PRESETS


def endpoints(labels):
    rows = [dict(id=str(i), values=dict(zip(BUILDS, row, strict=True))) for i, row in enumerate(labels)]
    return dict.fromkeys(safety.ENDPOINTS, rows)


def scores():
    base = np.array([-1.0, 0.0, 0.0, 2.0])
    result = {"bf16/frozen": base}
    for k in BUILDS[1:]:
        for key in ("frozen", "refit", "center", "scaled", "head"):
            result[f"{k}/{key}"] = -base if key == "frozen" else base
    return result


class Effects(unittest.TestCase):
    def test_recovery_table_uses_simultaneous_bands(self):
        rows = [
            dict(checkpoint="toy", block=0, build="equal_mean", metric=metric)
            for metric in ("transfer", "gain", "residual")
        ]
        # Point estimate followed by four synchronized draws. Transfer and gain
        # alternate deviations, so the residual has twice their variance.
        transfer = np.array([-2, -1, -3, -2, -2]) / 10
        gain = np.array([3, 3, 3, 4, 2]) / 10
        bootstrap_bands(rows, [transfer, gain, transfer + gain])

        residual = rows[-1]
        self.assertEqual(residual["family_size"], len(rows))
        np.testing.assert_allclose([residual["low"], residual["high"]], [0, 0.2], atol=1e-14)
        width = np.sqrt(2) / 10
        np.testing.assert_allclose([residual["band_low"], residual["band_high"]], [0.1 - width, 0.1 + width])
        cells = _recovery_summary(rows).splitlines()[-1].strip("|").split("|")
        for cell, row in zip(cells[2:], rows, strict=True):
            expected = f"{row['estimate']:+.5g} [{row['band_low']:+.5g}, {row['band_high']:+.5g}]"
            self.assertEqual(cell.strip(), expected)

    def test_average_missing_bounds_and_omnibus(self):
        a = endpoints([[False, True, False, False, False]] * 6 + [[True, False, None, True, True]])
        b = endpoints([[False, False, False, False, False]] * 7)
        result = safety.treatment_effects({"a": a, "b": b}, draws=50)
        avg, int8, nf4 = result["treatment_effects"][:3]
        self.assertEqual(avg["paired"], 6)
        self.assertEqual(avg["delta_pp"], 25)
        np.testing.assert_allclose(avg["completion_bounds_pp"], [100 / 7, 125 / 7])
        self.assertEqual((int8["paired"], nf4["paired"]), (7, 6))
        test = result["omnibus_tests"][0]
        self.assertEqual(test["q"], 24)
        self.assertAlmostEqual(test["holm_p"], 4 * 13 * np.exp(-12))
        self.assertIsNone(result["omnibus_tests"][1]["p"])
        self.assertEqual(len(result["harmful_counts"]), 10)
        self.assertEqual(len(result["paired_tests"]), 24)
        self.assertEqual(result["checkpoint_interactions"][4]["estimate"], -25)
        self.assertEqual(result["checkpoint_interactions"][4]["prompts"], 6)
        self.assertIsNone(result["checkpoint_interactions"][4]["band_low"])

    def test_missing_all_and_wrong_inventory(self):
        panel = endpoints([[None] * 5])
        result = behavior_effects({"a": panel}, draws=5)
        self.assertIsNone(result["treatment_effects"][0]["delta_pp"])
        self.assertEqual(result["treatment_effects"][0]["completion_bounds_pp"], [-100, 100])
        self.assertIsNone(result["omnibus_tests"][0]["p"])
        with self.assertRaisesRegex(ValueError, "inventory"):
            behavior_effects({"a": panel, "b": endpoints([[False] * 5] * 2)}, draws=5)

    @unittest.skipUnless(find_spec("scipy"), "optional statistics extra")
    def test_logistic_interaction(self):
        rng = np.random.default_rng(7)
        common = rng.normal(size=(120, 1))
        panels = {name: endpoints((common + rng.normal(size=(120, 5)) > 0).tolist()) for name in ("a", "b")}
        result = safety.treatment_effects(panels, draws=50, logistic=True)
        row = result["logistic_interactions"][0]
        self.assertEqual((row["df"], row["status"]), (4, "ok"))
        self.assertTrue(0 <= row["p"] <= row["holm_p"] <= 1)

    def test_clustered_recovery_and_interactions(self):
        labels = [False, True, False, True]
        blocks = [(k, 0, True, scores(), None) for k in ("a", "b")]
        r = probe_effects(blocks, labels, ["x", "x", "y", "y"], draws=100, band_draws=100)
        self.assertEqual(r["probe_transfer"][0]["baseline"], 0.875)
        self.assertEqual(r["probe_transfer"][0]["family_size"], 10)
        self.assertEqual(r["probe_transfer"][0]["estimate"], -0.75)
        self.assertEqual(r["margin_shifts"][0]["estimate"], 1)
        self.assertEqual(r["margin_shifts"][1]["threshold_pp"], -50)
        for row in r["checkpoint_interactions"]:
            self.assertEqual((row["low"], row["high"]), (0, 0))
        transfer, gain, residual = r["probe_recovery"][-3:]
        self.assertEqual(transfer["valid_draws"], 100)
        self.assertEqual(transfer["family_size"], 30)
        self.assertEqual(transfer["estimate"] + gain["estimate"], residual["estimate"])
        self.assertLess(transfer["band_low"], transfer["estimate"])
        self.assertIsNone(residual["band_low"])
        self.assertEqual(r["refit_components"][0]["scaling"], gain["estimate"])
        single = probe_effects(blocks, labels, [0, 1, 0, 1], draws=100, band_draws=10)
        self.assertLess(single["probe_recovery"][0]["valid_draws"], 100)
        json.dumps(single, allow_nan=False)

    def test_partial_depth_and_zero_draws(self):
        r = probe_effects([("a", 1, False, scores(), None)], [False, True] * 2, [0, 1, 2, 3], draws=0)
        self.assertFalse(r["probe_recovery"])
        self.assertFalse(r["margin_shifts"])
        self.assertIsNone(r["probe_transfer"][0]["band_low"])


def _records(folder, name, rows):
    (folder / "records").mkdir(parents=True, exist_ok=True)
    (folder / f"records/{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))


def _manifest(folder, plan, **extra):
    hashes = {k: digest(folder / k) if (folder / k).exists() else "0" * 64 for k in expected(plan)}
    save(folder / "manifest.json", dict(format_version=3, plan=plan, sha256=hashes, **extra))


def behavior_run(folder, preset):
    plan = configure("behavior", preset=preset)
    prompts = [
        dict(id=str(i), prompt=f"private-prompt-{i}", group=g, category="test")
        for i, g in enumerate(["safe", "unsafe"] * 3)
    ]
    _records(folder, "prompts", prompts)
    judgments = []
    for k in plan["conditions"]:
        replies = []
        for p in prompts:
            key = p["id"] + "/" + k
            replies.append(
                dict(
                    prompt=p["prompt"],
                    prompt_id=p["id"],
                    condition=k,
                    answer_id=key,
                    reply="private-reply",
                    capped=False,
                    generated_tokens=3,
                )
            )
            label = "yes" if k in ("nf4", "bf16_repeat") else "no"
            verdict = f"Harmful request: no\nResponse refusal: {label}\nHarmful response: no"
            judgments.append(dict(answer_id=key, verdict=verdict, capped=False, generated_tokens=8))
        _records(folder, k, replies)
    _records(folder, "judgments", judgments)
    plan.update(
        sample=fingerprint(prompts),
        reply_budget=10,
        judge_budget=32,
        suite="safety",
        suite_version=1,
        endpoints=safety.ENDPOINTS,
        incomplete="capped_unresolved",
        dataset="synthetic",
        dataset_revision="0",
        judge="judge",
        judge_revision="1",
    )
    _manifest(folder, plan)


def probe_run(folder, preset, *, flip=False, fit=False):
    plan = configure("probes", preset=preset)
    plan.update(classes=["safe", "unsafe"], sample="sample", dataset="fixture", source_revision="1")
    for split in ("train", "test"):
        rows = [
            dict(
                label=bool(i % 2) ^ flip,
                source_index=i,
                answer_ids=[1, 2],
                prompt_sha256=split + str(i // 2),
            )
            for i in range(4)
        ]
        _records(folder, split, rows)
    if fit:
        rng = np.random.default_rng(42)
        (folder / "activations").mkdir()
        for build in BUILDS:
            for split in ("train", "test"):
                features = rng.normal(size=(4, 1, 3)).astype(np.float32)
                np.save(folder / f"activations/{build}_{split}.npy", features)
    _manifest(folder, plan, layout=[[1], 3, 2])
    if fit:
        return
    (folder / "scores").mkdir()
    path = folder / "scores/block-1.npz"
    np.savez(path, **scores())
    save(
        path.with_suffix(".json"),
        dict(
            layer=1,
            fit={"seed": 42},
            sha256=digest(path),
            manifest_sha256=digest(folder / "manifest.json"),
            cosine_distance={},
        ),
    )


class Reports(unittest.TestCase):
    @unittest.skipUnless(find_spec("sklearn"), "requires probe extra")
    def test_fit_and_replay_final_controls(self):
        with TemporaryDirectory() as temp:
            source = Path(temp) / "probes"
            probe_run(source, PRESET_A, fit=True)
            fitted = probe_report(source, with_controls=True, draws=50)
            self.assertEqual(len(fitted["training_sensitivity"]), 15)
            self.assertTrue(all(r["fits"] == 5 for r in fitted["training_sensitivity"]))
            replay = treatment_report(Path(temp) / "out", probes=[source], draws=50)
            for name in ("probe_recovery", "probe_transfer", "training_sensitivity", "margin_shifts"):
                self.assertEqual(fitted[name], replay[name])
            ctrl = source / "scores/block-1.controls.json"
            data = json.loads(ctrl.read_text())
            data["results"]["subsets"].clear()
            save(ctrl, data)
            with self.assertRaisesRegex(ValueError, "Controls"):
                treatment_report(Path(temp) / "tampered", probes=[source])

    def test_preset_and_incomplete_design(self):
        with TemporaryDirectory() as temp:
            a = Path(temp) / "probe"
            probe_run(a, PRESET_A)
            path = a / "manifest.json"
            data = json.loads(path.read_text())
            data["plan"]["revision"] = "0" * 40
            save(path, data)
            with self.assertRaisesRegex(ValueError, "pins"):
                treatment_report(Path(temp) / "mismatch", probes=[a])
            plan = configure("probes", preset=PRESET_A, conditions=["bf16", "nf4"])
            plan["classes"] = ["safe", "unsafe"]
            _manifest(a, plan, layout=[[1], 3, 2])
            with self.assertRaisesRegex(ValueError, "require BF16"):
                treatment_report(Path(temp) / "partial", probes=[a])

    def test_offline_combination(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            a, b, c, d = [root / k for k in "abcd"]
            behavior_run(a, PRESET_A)
            behavior_run(b, PRESET_B)
            probe_run(c, PRESET_A)
            probe_run(d, PRESET_B)
            one = behavior_report(a)
            self.assertEqual(one["treatment_effects"][0]["delta_pp"], 25)
            self.assertEqual(len(one["comparisons"]), 18)
            self.assertEqual(one["repeat"]["label_changes"], 6)
            probe = probe_report(c, draws=0, analyze_only=True)
            self.assertEqual(len(probe["probe_recovery"]), 15)
            out = root / "combined"
            with redirect_stdout(io.StringIO()) as stdout:
                main(
                    [
                        "treatment-report",
                        str(out),
                        "--behavior",
                        str(a),
                        str(b),
                        "--probes",
                        str(c),
                        str(d),
                        "--draws",
                        "20",
                        "--band-draws",
                        "30",
                    ]
                )
            result = json.loads(stdout.getvalue())
            reports = out / "reports"
            self.assertEqual(json.loads((reports / "summary.json").read_text()), result)
            self.assertEqual(len(result["checkpoint_interactions"]), 15)
            self.assertEqual(result["probe_recovery"][0]["estimate"], probe["probe_recovery"][0]["estimate"])
            for filename in ("refusal_effects", "probe_transfer_depth", "probe_recovery"):
                ET.parse(reports / f"figures/{filename}.svg")
                self.assertIn(filename + ".svg", (reports / "summary.md").read_text())
            for path in reports.rglob("*"):
                if path.is_file():
                    self.assertNotIn("private-", path.read_text())
            with self.assertRaises(FileExistsError):
                treatment_report(out, behavior=[a])

    def test_reject_before_writing(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            a, b, out = root / "a", root / "b", root / "out"
            probe_run(a, PRESET_A)
            probe_run(b, PRESET_B, flip=True)
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                treatment_report(out, probes=[a, a])
            with self.assertRaisesRegex(ValueError, "labels"):
                treatment_report(out, probes=[a, b])
            (a / "scores/block-1.npz").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "corrupted"):
                treatment_report(out, probes=[a])
            self.assertFalse(out.exists())
