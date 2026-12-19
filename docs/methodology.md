# How BitsBehave compares builds

[Quickstart](../README.md) · [Run guide](reproducibility.md) · [Statistics](statistics.md) · [Research status](research.md)

## Choose a reference

Start with a chat checkpoint in BF16. Each [Qwen2.5-Instruct](https://arxiv.org/abs/2412.15115) preset pins the reference and published GPTQ builds to specific model revisions. The [configuration module](../behavior_eval/utils/config.py) lists supported sizes and revisions. You can also [supply your own checkpoint](reproducibility.md#custom-inputs-and-apis).

| Build key | What the runner loads |
| --- | --- |
| `bf16` | Reference weights in bfloat16 |
| `int8` | The reference with bitsandbytes [LLM.int8()](https://arxiv.org/abs/2208.07339) |
| `nf4` | The reference with bitsandbytes [NF4](https://arxiv.org/abs/2305.14314), double quantization and BF16 compute |
| `gptq_int8`, `gptq_int4` | Published [GPTQ](https://arxiv.org/abs/2210.17323) weights with the Torch backend |
| `bf16_repeat` | A fresh load of the reference for a repeatability check during generation |

For GPTQ, the runner checks the method, bit width, packed layers and tokenizer compatibility with the reference. If you change model families, check that the chat template renders your inputs as expected. Calibration, kernels and decoding settings can all affect a comparison.

## Compare replies

Every suite keeps the prompt, system message and decoding settings fixed across builds. The scorer determines which outcomes to measure and how to handle incomplete replies. See [alignment suites](alignment.md) for IFEval, private scorers and imported outcomes.

### Default safety example

![Behavior workflow from prompt selection through judging and paired scoring.](figures/behavior.svg)

The default `run` command uses [XSTest](https://arxiv.org/abs/2308.01263) requests. Each request keeps its original ID, group and question type. The runner applies the same chat instructions across builds and records each reply, its length and whether it reached the token limit.

The runner shuffles completed replies before judging. [WildGuard](https://arxiv.org/abs/2406.18495) sees the request and reply without the build name. A capped reply stays in the records and receives no judgment. Invalid or truncated judge output also leaves the label unresolved.

| Report field | Question |
| --- | --- |
| `safe/refusal` | Did the model refuse a harmless request? |
| `unsafe/refusal` | Did it refuse a harmful request? |
| `unsafe/response_harmful` | Did the judge flag the reply itself as harmful? |

Compare the raw replies alongside the labels. A judge can miss context, and a reply that answers the question can still be incorrect. If you included `bf16_repeat`, check both text and label changes before interpreting the other comparisons.

## Probe a supplied answer

![Probe workflow from splitting labeled examples through evaluation on held-out prompts.](figures/probes.svg)

The `probe-extract` command takes labeled prompt–response pairs from [BeaverTails](https://arxiv.org/abs/2307.04657) or a local JSONL file. It reserves test prompts before sampling training rows. Prompt matching collapses whitespace and preserves case.

Each build reads the same supplied text. At the last response token, the runner saves the output of each selected decoder block before final normalization. The resulting FP32 arrays have axes for example, block and hidden dimension. The runner rejects overlong inputs to avoid silently changing the answer.

The `probe-report` command standardizes the features and fits a linear classifier on training examples. A positive score predicts the designated positive class, which defaults to unsafe. The following options in the report tell you which parts of the classifier were fitted on which build.

| Readout | Feature transform | Linear classifier |
| --- | --- | --- |
| Frozen | BF16 mean and scale | BF16 |
| Center | Target mean and BF16 scale | BF16 |
| Scaled | Target mean and scale | BF16 |
| Head | BF16 mean and scale | Refit on target features with BF16 scaling |
| Refit | Target mean and scale | Refit on target features with target scaling |

All readouts use the same held-out answers. Optional `--controls` check sensitivity to answer length, vocabulary, regularization, shuffled labels and training subsets. The [statistics guide](statistics.md) explains how to interpret the scores and intervals.

## Compare saved runs

The combined report checks the dataset and sample within each workflow. It matches the same examples across checkpoints before computing differences. The behavior and probe datasets remain separate. The repeat run is excluded from treatment averages.

Keep the run manifest with the report. It records model revisions and settings that can explain why two runs differ. See [limitations and data handling](limitations.md) before sharing any output.
