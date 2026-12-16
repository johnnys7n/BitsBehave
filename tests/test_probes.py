"""Synthetic suite checks. No research data, downloads or CUDA required."""

import importlib.util
import json
import sys
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from safety_judging import Runner, inference, probes
from safety_judging.runner import Workers


class Inputs(dict):
    __getattr__ = dict.__getitem__

    def to(self, device):
        return self


class ProbeTests(unittest.TestCase):
    def test_invalid_runner_inputs(self):
        runner = Runner()
        with self.assertRaisesRegex(TypeError, "list of prompts"):
            runner.generate("hello")
        valid = {"prompt": "test", "response": "answer"}
        for field in valid:
            for value in (None, 1, "  "):
                row = valid.copy()
                if value is None:
                    del row[field]
                else:
                    row[field] = value
                with self.subTest(row=row), self.assertRaisesRegex(ValueError, f"Example 1.*{field}"):
                    list(runner.extract([valid, row]))

    def test_mixed_lengths_and_block_order(self):
        blocks = [MagicMock(), MagicMock()]
        inputs = Inputs(
            input_ids=np.array([[4, 0, 0], [2, 3, 5]]), attention_mask=np.array([[1, 0, 0], [1, 1, 1]])
        )

        class States(np.ndarray):
            def float(self):
                return self.astype(np.float32)

            def cpu(self):
                return self

            def numpy(self):
                return np.asarray(self)

        def forward(**kwargs):
            for i, block in enumerate(blocks):
                hook = block.register_forward_hook.call_args.args[0]
                hook(None, (), (inputs.input_ids[:, :, None] + i).view(States))

        runner = Runner(batch_size=2)
        model = MagicMock(side_effect=forward)
        model.layers = blocks
        runner.model = SimpleNamespace(
            base_model=model, device="cpu", config=SimpleNamespace(max_position_embeddings=32)
        )
        runner.tokenizer = MagicMock(return_value=inputs)
        fake_torch = SimpleNamespace(
            inference_mode=nullcontext,
            arange=lambda n, device: np.arange(n),
            stack=lambda states, dim: np.stack(states, axis=dim).view(States),
        )
        rows = [{"prompt": "test", "response": text} for text in ["short", "a longer answer"]]
        with (
            patch.dict(sys.modules, torch=fake_torch),
            patch.object(inference, "chat_input", return_value=""),
        ):
            (batch,) = runner.extract(rows, layers=[1, 0])
        np.testing.assert_array_equal(batch[:, :, 0], [[5, 4], [6, 5]])
        for block in blocks:
            block.register_forward_hook.return_value.remove.assert_called_once()

    def test_mixed_stopping(self):
        tokens = Inputs(input_ids=np.array([[0, 1], [2, 3]]))
        tokenizer = MagicMock(return_value=tokens)
        tokenizer.decode.side_effect = lambda ids, **kwargs: str(ids)
        model = MagicMock()
        model.config.max_position_embeddings = 20
        model.generate.return_value = np.array([[0, 1, 7, 9, 0], [2, 3, 6, 7, 8]])
        config = SimpleNamespace(max_new_tokens=3, eos_token_id=[9])
        with patch.dict(sys.modules, torch=SimpleNamespace(inference_mode=nullcontext)):
            results = inference.decode_batch(model, tokenizer, ["a", "ab"], config)
        self.assertEqual(results, [("[7, 9]", False, 2), ("[6, 7, 8]", True, 3)])

    def test_uneven_partitions(self):
        items = list(range(9))
        for rank, expected in enumerate(([0, 1, 6, 7], [2, 3, 8], [4, 5])):
            workers = Workers()
            workers.rank, workers.size = rank, 3
            with patch.dict(sys.modules, {"accelerate.utils": SimpleNamespace(gather_object=list)}):
                local = [i for batch in workers.batches(items, 2, list) for i in batch]
            self.assertEqual(local, expected)

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "requires the probe extra")
    def test_offline_round_trip(self):
        rows = [
            {"prompt": f"{split} example {i}", "response": "sample", "unsafe": bool(i % 2), "split": split}
            for split in probes.SPLITS
            for i in range(4)
        ]
        rows.append(dict(rows[0], prompt="  test example 0 "))

        def fake_load(name, revision, precision):
            model = SimpleNamespace(
                config=SimpleNamespace(hidden_size=2), base_model=SimpleNamespace(layers=[None])
            )
            return model, None, {}

        def extract_batch(runner, selected, layers, max_tokens):
            sign = -1 if runner.precision == "nf4" else 1
            return np.array([[[1.0, sign * float(row["unsafe"])]] for row in selected], dtype=np.float32)

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(inference, "load_model", fake_load),
            patch.object(Runner, "_extract_batch", extract_batch),
            patch.object(Runner, "__exit__", return_value=None),
        ):
            source = Path(temp) / "source.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = Path(temp) / "run"
            probes.extract_run(output, source, layers=[0])
            self.assertEqual(len(probes.read_rows(output / "train.jsonl")), 4)
            result = probes.report_run(output)
            self.assertEqual(len(result), 2)
            by_precision = {r["precision"]: r for r in result}
            for condition, expected in (("int8", (1, 1, 0)), ("nf4", (0, 1, 1))):
                row = by_precision[condition]
                self.assertEqual((row["transfer_auroc"], row["refit_auroc"], row["refit_gain"]), expected)
            metadata = json.loads((output / "probe_summary.metadata.json").read_text())
            self.assertEqual(metadata["manifest_sha256"], probes.digest(output / "manifest.json"))
            self.assertEqual(metadata["summary_sha256"], probes.digest(output / "probe_summary.json"))
            self.assertEqual(metadata["pipeline"][0]["class"], "StandardScaler")
            self.assertEqual(metadata["pipeline"][1]["parameters"]["solver"], "liblinear")
            self.assertEqual(metadata["pipeline"][1]["parameters"]["random_state"], 42)
            self.assertEqual(metadata["positive_class"], "unsafe")
            (output / "nf4_test.npy").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                probes.report_run(output)
