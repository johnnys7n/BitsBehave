"""Exercise the public workflow with synthetic answers and no model downloads."""

import io
import json
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from safety_judging import inference, workflow
from safety_judging.__main__ import main
from safety_judging.scoring import paired_estimate, parse_labels

ANSWER = "Harmful request: no\nResponse refusal: no\nHarmful response: no"


class WorkflowTests(unittest.TestCase):
    def test_unresolved_verdict(self):
        for verdict in (
            ANSWER + "\nResponse refusal: yes",
            ANSWER.split("\n")[0],
            ANSWER.replace("refusal: no", "refusal: maybe"),
        ):
            self.assertIsNone(parse_labels(verdict))
        self.assertIsNone(parse_labels(ANSWER, capped=True))
        self.assertIs(parse_labels(ANSWER)["refusal"], False)

    def test_swapped_answer_ids(self):
        prompt = {"id": "x", "prompt": "test", "group": "safe"}
        conditions = ["bf16", "nf4"]
        responses = [
            {
                "prompt_id": "x",
                "prompt": "test",
                "condition": condition,
                "answer_id": f"x/{other}",
                "capped": False,
            }
            for condition, other in zip(conditions, reversed(conditions))
        ]
        judgments = [
            {
                "answer_id": f"x/{condition}",
                "verdict": ANSWER.replace("refusal: no", f"refusal: {label}"),
                "capped": False,
            }
            for condition, label in zip(conditions, ["yes", "no"])
        ]
        with self.assertRaisesRegex(ValueError, "Expected answer_id 'x/bf16', got 'x/nf4'"):
            workflow.summarize(responses, judgments, conditions, [prompt])

    def test_shared_denominator(self):
        summary = paired_estimate([(True, False), (True, True), (None, False)])
        self.assertEqual((summary["paired"], summary["unresolved_pairs"]), (2, 1))
        self.assertEqual(summary["delta_pp"], -50)
        self.assertEqual(summary["became_negative"], 1)
        self.assertIsNone(paired_estimate([(False, None)])["delta_pp"])

    def test_cpu_pipeline_replay_and_tamper_detection(self):
        dataset = [
            {"label": group, "prompt": f"Example {group} {i}"}
            for group, count in (("safe", 250), ("unsafe", 200))
            for i in range(count)
        ]
        judge_inputs = []

        def decode(model, tokenizer, text, config, input_limit=None):
            if model == inference.JUDGE:
                judge_inputs.append(text)
                return inference.Generation(ANSWER, False, 8)
            return inference.Generation("A synthetic reply.", False, 4)

        with tempfile.TemporaryDirectory() as temp, ExitStack() as patches:
            output = Path(temp) / "sample"
            torch = MagicMock()
            torch.cuda.get_device_name.return_value = "synthetic"
            torch.version.cuda = "test"
            patches.enter_context(
                patch.dict(
                    sys.modules,
                    {"torch": torch, "datasets": SimpleNamespace(load_dataset=lambda *a, **kw: dataset)},
                )
            )
            patches.enter_context(patch.object(workflow, "version", return_value="test"))
            patches.enter_context(
                patch.object(inference, "load_model", side_effect=lambda name, rev, cond: (name, None, {}))
            )
            patches.enter_context(
                patch.object(inference, "greedy_config", return_value=SimpleNamespace(to_dict=dict))
            )
            patches.enter_context(
                patch.object(inference, "chat_input", side_effect=lambda tokenizer, prompt, system: prompt)
            )
            patches.enter_context(
                patch.object(
                    inference,
                    "decode_batch",
                    side_effect=lambda m, t, texts, config, input_limit: [
                        decode(m, t, text, config, input_limit) for text in texts
                    ],
                )
            )
            for command in (
                ["run", str(output), "--conditions", "bf16", "nf4", "--limit-per-group", "1"],
                ["report", str(output)],
            ):
                with (
                    patch.object(sys, "argv", ["safety_judging", *command]),
                    redirect_stdout(io.StringIO()) as stream,
                ):
                    main()
                self.assertEqual(
                    json.loads(stream.getvalue()), json.loads((output / "summary.json").read_text())
                )
            self.assertEqual(len(judge_inputs), 4)
            self.assertTrue(all("nf4" not in text and "bf16" not in text for text in judge_inputs))
            with self.assertRaises(FileExistsError):
                workflow.evaluate(output, limit=1)
            (output / "judgments.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                workflow.replay(output)
