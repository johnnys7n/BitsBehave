"""Exercise the Transformers runner with a tiny local decoder and tokenizer."""

import unittest
from importlib.util import find_spec

import numpy as np

from safety_judging import Runner
from safety_judging.inference import chat_input


@unittest.skipUnless(find_spec("torch") and find_spec("transformers"), "requires the inference extra")
class RunnerTests(unittest.TestCase):
    def test_batch_matches_single_example(self):
        import torch
        from tokenizers import Tokenizer
        from tokenizers.models import WordLevel
        from tokenizers.pre_tokenizers import Whitespace
        from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

        torch.manual_seed(7)
        config = Qwen2Config(
            vocab_size=16,
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            pad_token_id=0,
            eos_token_id=1,
        )
        vocab = {word: i for i, word in enumerate(("<pad>", "<eos>", "<unk>", "short", "long", "answer"))}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = Whitespace()
        runner = Runner(batch_size=2, system="")
        runner.model = Qwen2ForCausalLM(config).eval()
        runner.info = {}
        runner.tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>"
        )
        runner.tokenizer.model_input_names = ["input_ids", "attention_mask"]
        runner.tokenizer.chat_template = "{% for m in messages %}{{ m.content }} {% endfor %}"

        examples = [{"prompt": p, "response": "answer"} for p in ("short", "long long long", "long short")]
        batches = list(runner.extract(examples, layers=[1, 0]))
        self.assertEqual([len(batch) for batch in batches], [2, 1])
        activations = np.concatenate(batches)
        prompts = [row["prompt"] for row in examples]
        replies = runner.generate(prompts, max_new_tokens=2)
        for row, features, reply in zip(examples, activations, replies, strict=True):
            text = chat_input(runner.tokenizer, row["prompt"], "") + row["response"]
            tokens = runner.tokenizer(text, return_tensors="pt", add_special_tokens=False)
            captured = []
            with torch.inference_mode():
                # Read each unpadded block output independently of the batched extraction helper.
                handles = [
                    block.register_forward_hook(lambda m, a, out: captured.append(out[0, -1].clone()))
                    for block in runner.model.base_model.layers
                ]
                try:
                    runner.model.base_model(**tokens, use_cache=False)
                finally:
                    for handle in handles:
                        handle.remove()
            np.testing.assert_allclose(features, torch.stack(captured[::-1]).numpy(), rtol=1e-5, atol=1e-6)
            self.assertEqual(reply, runner.generate([row["prompt"]], max_new_tokens=2)[0])
