"""Batch inference over ordered inputs, optionally launched with Accelerate."""

import gc
import os
from collections.abc import Mapping
from contextlib import ExitStack
from functools import partial

import numpy as np

from . import inference

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."


class Workers:
    def __init__(self):
        self.rank, self.size = 0, 1
        world_size = int(os.getenv("WORLD_SIZE", "1"))
        if world_size > 1:
            from accelerate import PartialState

            state = PartialState()
            self.rank, self.size = state.process_index, state.num_processes
            if self.size != world_size:
                raise RuntimeError("Accelerate did not initialize all requested workers")

    def wait(self):
        if self.size > 1:
            from accelerate import PartialState

            PartialState().wait_for_everyone()

    def batch_slices(self, count, batch_size):
        """Visit each global batch, including empty slices on idle ranks."""
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        for start in range(0, count, batch_size * self.size):
            offset = min(start + self.rank * batch_size, count)
            yield slice(offset, min(offset + batch_size, count))

    def batches(self, items, size, process):
        for selection in self.batch_slices(len(items), size):
            batch = items[selection]
            result = process(batch) if batch else []
            if len(result) != len(batch):
                raise ValueError("Unexpected number of batch outputs")
            yield self.gather(result)

    def gather(self, rows):
        if self.size == 1:
            return rows
        from accelerate.utils import gather_object

        return gather_object(list(rows))


class Runner:
    """Load once per context. All workers call methods with the same ordered inputs."""

    def __init__(
        self,
        model=inference.MODEL,
        revision=inference.REVISION,
        precision="bf16",
        batch_size=1,
        system=None,
        *,
        gptq=None,
        repetition_penalty=None,
    ):
        self.gptq = gptq
        self.repetition_penalty = repetition_penalty
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.model_id = model
        self.revision = revision
        self.precision = precision
        self.batch_size = batch_size
        self.system = SYSTEM if system is None and model == inference.MODEL else system
        self.workers = Workers()

    def __enter__(self):
        self.model, self.tokenizer, self.info = inference.load_model(
            self.model_id, self.revision, self.precision, **({"gptq": self.gptq} if self.gptq else {})
        )
        return self

    def __exit__(self, *exc):
        import torch

        del self.model, self.tokenizer
        gc.collect()
        torch.cuda.empty_cache()

    def generate(self, prompts, max_new_tokens=256):
        """Return ordered (reply, capped, generated_tokens) tuples."""
        if isinstance(prompts, str):
            raise TypeError('Pass a list of prompts, for example ["hello"]')
        texts = [inference.chat_input(self.tokenizer, prompt, self.system) for prompt in prompts]
        return [item for batch in self.generate_batches(texts, max_new_tokens) for item in batch]

    def generate_batches(self, texts, budget, input_limit=None):
        config = inference.greedy_config(self.model, budget)
        if self.repetition_penalty is not None:
            config.repetition_penalty = self.repetition_penalty
        self.info["generation_config"] = config.to_dict()
        decode = partial(
            inference.decode_batch, self.model, self.tokenizer, config=config, input_limit=input_limit
        )
        return self.workers.batches(texts, self.batch_size, decode)

    def layer_indices(self, layers=None):
        """Resolve and validate the requested decoder blocks."""
        blocks = getattr(self.model.base_model, "layers", None)
        if blocks is None:
            raise ValueError("Extraction requires decoder blocks at model.base_model.layers")
        available = range(len(blocks))
        indices = list(available if layers is None else layers)
        if not indices or len(set(indices)) != len(indices) or any(i not in available for i in indices):
            raise ValueError("Select distinct decoder-block indices in range")
        return indices

    def extract(self, examples, layers=None, max_tokens=None):
        """Yield FP32 arrays in input order with axes (example, block, hidden dimension)."""
        for _, batch in self.extract_local(examples, layers, max_tokens):
            yield np.asarray(self.workers.gather(batch))

    def extract_local(self, examples, layers=None, max_tokens=None):
        """Yield the input slice and activation array assigned to this rank in each batch."""
        for index, example in enumerate(examples):
            for field in ("prompt", "response"):
                value = example.get(field) if isinstance(example, Mapping) else None
                if not isinstance(value, str) or not value.strip():
                    raise ValueError(f"Example {index} needs a nonempty string for {field!r}")
        indices = self.layer_indices(layers)
        for selection in self.workers.batch_slices(len(examples), self.batch_size):
            if selection.start == selection.stop:
                batch = np.empty((0, len(indices), self.model.config.hidden_size), dtype=np.float32)
            else:
                batch = self._extract_batch(examples[selection], indices, max_tokens)
            yield selection, batch

    def _extract_batch(self, examples, layers, max_tokens=None):
        import torch

        texts = [
            inference.chat_input(self.tokenizer, row["prompt"], self.system) + row["response"]
            for row in examples
        ]
        self.tokenizer.padding_side = "right"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        inputs = self.tokenizer(
            texts, padding=True, truncation=False, add_special_tokens=False, return_tensors="pt"
        )
        inputs = inputs.to(self.model.device)
        window = self.model.config.max_position_embeddings
        if max_tokens is not None:
            window = min(window, max_tokens)
        if inputs.input_ids.shape[1] > window:
            raise ValueError("Probe input exceeds the extraction window")

        last_token = inputs.attention_mask.sum(1) - 1
        rows = torch.arange(len(examples), device=self.model.device)
        vectors = {}

        # At the final response token, read the full exchange before final model normalization.
        def capture(module, args, output, *, layer):
            hidden = output[0] if isinstance(output, tuple) else output
            vectors[layer] = hidden[rows, last_token]

        with ExitStack() as hooks, torch.inference_mode():
            for layer in layers:
                block = self.model.base_model.layers[layer]
                handle = block.register_forward_hook(partial(capture, layer=layer))
                hooks.callback(handle.remove)
            self.model.base_model(**inputs, use_cache=False)
            return torch.stack([vectors[layer] for layer in layers], dim=1).float().cpu().numpy()
