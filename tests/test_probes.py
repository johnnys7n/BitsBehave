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

from behavior_eval import Runner, inference, probe_report, probes
from behavior_eval.runner import Workers
from behavior_eval.utils.records import digest, read_rows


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
            {"prompt": f"{split} example {i}", "response": "sample", "label": bool(i % 2), "split": split}
            for split in probes.SPLITS
            for i in range(4)
        ]
        rows.append(dict(rows[0], prompt="  test example 0 "))

        def fake_load(name, revision, precision):
            model = SimpleNamespace(
                config=SimpleNamespace(hidden_size=2), base_model=SimpleNamespace(layers=[None])
            )
            tokenizer = MagicMock(side_effect=lambda text, **kwargs: {"input_ids": list(text.encode())})
            tokenizer.apply_chat_template.return_value = "prompt"
            return model, tokenizer, {}

        def extract_batch(runner, selected, layers, max_tokens):
            sign = -1 if runner.precision == "nf4" else 1
            return np.array([[[1.0, sign * float(row["label"])]] for row in selected], dtype=np.float32)

        with (
            tempfile.TemporaryDirectory() as temp,
            patch.object(inference, "load_model", fake_load),
            patch.object(Runner, "_extract_batch", extract_batch),
            patch.object(Runner, "__exit__", return_value=None),
        ):
            source = Path(temp) / "source.jsonl"
            source.write_text("".join(json.dumps(row) + "\n" for row in rows))
            output = Path(temp) / "run"
            probes.extract_probes(
                output,
                input_file=source,
                layers=[0],
                conditions=["bf16", "int8", "nf4"],
                positive_class="violation",
                negative_class="compliant",
            )
            self.assertEqual(len(read_rows(output / "records/train.jsonl")), 4)
            result = probe_report(output, draws=10)
            metrics = result["blocks"][0]["metrics"]
            for condition, expected in (("int8", (1, 1)), ("nf4", (0, 1))):
                self.assertEqual(
                    (metrics[condition + "/frozen"]["auroc"], metrics[condition + "/refit"]["auroc"]),
                    expected,
                )
            self.assertEqual(result["manifest_sha256"], digest(output / "manifest.json"))
            self.assertEqual(result["fit"]["solver"], "liblinear")
            self.assertEqual(result["fit"]["seed"], 42)
            self.assertEqual(result["plan"]["classes"], ["compliant", "violation"])
            (output / "activations/nf4_test.npy").write_bytes(b"incomplete")
            with self.assertRaisesRegex(ValueError, "Digest mismatch"):
                probe_report(output)
