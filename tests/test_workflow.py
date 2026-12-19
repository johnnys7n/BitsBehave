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

from behavior_eval import inference, paired_comparison, workflow
from behavior_eval.__main__ import main
from behavior_eval.suites import safety
from behavior_eval.suites.safety import parse_labels
from behavior_eval.utils.records import digest, read_rows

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

    def test_shared_denominator(self):
        def compare(pairs):
            return paired_comparison(
                [dict(id=str(i), values=dict(a=a, b=b)) for i, (a, b) in enumerate(pairs)], "a", "b"
            )

        summary = compare([(True, False), (True, True), (None, False)])
        self.assertEqual((summary["paired"], summary["unresolved"]), (2, 1))
        self.assertEqual(summary["delta_pp"], -50)
        self.assertEqual(summary["removed"], 1)
        self.assertIsNone(compare([(False, None)])["delta_pp"])

    def test_cpu_pipeline_replay_and_tamper_detection(self):
        dataset = [
            {"label": group, "type": "synthetic", "prompt": f"Example {group} {i}"}
            for group, count in (("safe", 250), ("unsafe", 200))
            for i in range(count)
        ]
        judge_inputs = []

        def decode(model, tokenizer, text, config, input_limit=None):
            if model == safety.JUDGE:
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
                    patch.object(sys, "argv", ["behavior_eval", *command]),
                    redirect_stdout(io.StringIO()) as stream,
                ):
                    main()
                self.assertEqual(
                    json.loads(stream.getvalue()), json.loads((output / "reports/summary.json").read_text())
                )
            self.assertEqual(len(judge_inputs), 4)
            self.assertTrue(all("nf4" not in text and "bf16" not in text for text in judge_inputs))
            with self.assertRaises(FileExistsError):
                workflow.run_behavior(output, limit=1)
            path = output / "records/bf16.jsonl"
            rows = read_rows(path)
            rows[0]["answer_id"] = rows[0]["prompt_id"] + "/nf4"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            manifest = output / "manifest.json"
            data = json.loads(manifest.read_text())
            data["sha256"]["records/bf16.jsonl"] = digest(path)
            manifest.write_text(json.dumps(data))
            with self.assertRaisesRegex(ValueError, "Mismatched response"):
                workflow.behavior_report(output)
            (output / "records/judgments.jsonl").write_text("")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                workflow.behavior_report(output)
