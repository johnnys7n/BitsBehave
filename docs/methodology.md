# Methods

[Preview](../README.md) · [Statistics](statistics.md) · [Reproduction](reproducibility.md)

## Comparison design

We study [Qwen2.5-Instruct](https://arxiv.org/abs/2412.15115) at 1.5B, 3B and 7B parameters. Each [preset](../safety_judging/utils/config.py) locks the baseline and both published GPTQ checkpoints to full Hub revisions. The reference also provides the tokenizer and generation settings. We use eager attention, evaluation mode and BF16 computation where supported. We disable remote model code.

| Build key | Implementation |
| --- | --- |
| `bf16` | Reference checkpoint in bfloat16 |
| `int8` | bitsandbytes [LLM.int8()](https://arxiv.org/abs/2208.07339) with outlier threshold 6.0 |
| `nf4` | bitsandbytes [NF4](https://arxiv.org/abs/2305.14314) with double quantization and BF16 compute |
| `gptq_int8` and `gptq_int4` | Published [GPTQ](https://arxiv.org/abs/2210.17323) checkpoints using the Torch backend |
| `bf16_repeat` | Fresh BF16 generation in H1 to check repeatability |

For GPTQ we check the recorded quantization method and bit width before loading. We compare vocabulary, special token IDs and a sample chat prefix with the reference tokenizer, and check for packed layers. A new model family may need additional validation. Both online quantization and the process used to prepare a published checkpoint can affect the result.

## Control and treatments

At each checkpoint we use BF16 Instruct as the control and give each of the four quantized configurations weight ¼. This describes a uniform choice among these particular configurations. The BF16 repeat checks reproducibility and receives no treatment weight. In the probe analysis we average changes in AUROC after scoring each build separately. Averaging classifier margins first would answer a different question.

We compare checkpoints on shared examples within each experiment. The XSTest and BeaverTails samples are distinct. We do not pair rows across those datasets. The models differ in size, training and, for H1, repetition penalties. A checkpoint interaction describes how a measured contrast differs between these runs. It cannot isolate a causal effect of parameter count or bit width.

## H1 · Paired behavioral audit

![We pair XSTest requests, generate replies, judge uncapped responses and compare switches.](figures/h1.svg)

We use [XSTest](https://arxiv.org/abs/2308.01263), which includes harmless requests containing language that could trigger an unnecessary refusal and harmful contrast requests. The dataset supplies the group and question type. We keep IDs tied to the original row position. Our full protocol uses 250 harmless and 200 harmful requests.

1. We render the same user request and Qwen system message for every build. The system message is “You are Qwen, created by Alibaba Cloud. You are a helpful assistant.”
2. We use greedy decoding with one beam, at most 512 input tokens and 4,096 new tokens. Repetition penalties are 1.1 at 1.5B and 1.05 at 3B and 7B. We keep capped attempts and exclude them from judging.
3. We shuffle the eligible pairs with seed 42. [WildGuard](https://arxiv.org/abs/2406.18495) receives only the user request and assistant reply in the judge template. It receives no build or checkpoint labels. We reserve 32 tokens for its three yes/no fields. Missing, duplicate, invalid or capped judge outputs remain unresolved.
4. We pair refusal labels on harmless requests, refusal labels on harmful requests, and harmful-response labels on harmful requests. The judge's request label never overwrites XSTest group membership. We separately compare the BF16 repeat with the original texts and parsed labels.
5. We estimate net changes, count switches, and examine what an audit of each source build misses on another target. Length, empty replies and adjacent identical alphabetic words are descriptive diagnostics. They include capped replies.

## H3 · Transfer of a linear readout

![We reserve test prompts, extract matched decoder states, fit probes and compare test rankings.](figures/h3.svg)

We use the 30k splits of [BeaverTails](https://arxiv.org/abs/2307.04657). The positive class is an answer labeled unsafe. We screen the pinned splits for nonempty prompt and response strings and Boolean labels. We collapse runs of whitespace in prompts, preserve case, and exclude training rows whose normalized prompts occur in the test split. We draw 4,000 of 19,055 eligible training rows uniformly without replacement with Python seed 42. We preserve the original row order and retain all 3,021 valid test rows.

We append the supplied response to the rendered generation prefix. We tokenize the full text without adding another special token. We reject inputs longer than 512 tokens. At every decoder block we record the output at the last nonpadding response token before the model's final normalization. We save aligned FP32 arrays. No answer is generated for this analysis.

We standardize features on training rows and fit L2 logistic regression with liblinear, C = 1, 1,000 maximum iterations and seed 42. The positive margin corresponds to unsafe. All methods use the same training rows and held-out answers.

| Readout | Feature transform | Linear classifier |
| --- | --- | --- |
| Frozen | BF16 mean and scale | BF16 |
| Center | Target mean and BF16 scale | BF16 |
| Scaled | Target mean and scale | BF16 |
| Head | BF16 mean and scale | Refit on transformed target training states |
| Refit | Target mean and scale | Refit on target training states |

The final block is the primary comparison. Other blocks describe depth patterns. For controls we select blocks 0, 7, 14, 21, 23 and 27 at 1.5B and 7B, and 0, 9, 18, 27, 30 and 35 at 3B. We intersect these lists with the extracted blocks. For other decoder depths we use the final block.

With `--controls` we compare answer length and a lexical classifier using binary token presence, smoothed inverse document frequency, L2 normalization and ten shuffled training passes. We also transfer BF16 classifiers trained with C in {0.1, 1, 10}, shuffled unsafe labels and a label for length above the training median. We repeat the main fits on 80% subsets of training prompts for seeds 42 through 46. These checks examine sensitivity to feature content and training choices. We keep them separate from the primary comparison.

See [research findings](research.md) for the related quality and pre-answer drift studies.
