# Scope, limitations and third-party resources

[Preview](../README.md) · [Methods](methodology.md) · [Running the library](reproducibility.md)

## What the results support

We can identify paired changes in automated judgments and test whether a particular linear readout transfers across builds. A refusal to a harmless request can indicate over-refusal. A non-refusal can still be incorrect, unhelpful or harmful. A small number of harmful-response labels cannot establish equivalent safety. We have no independent human validation of the judge. A useful next study would blind reviewers to the build, sample both stable and changed replies, and estimate disagreement with uncertainty.

The comparisons cover one instruction-tuned model family, specific checkpoints, one decoding procedure and English-language benchmarks. A published GPTQ build differs from an online bitsandbytes conversion in several ways. We cannot isolate bit width, calibration data or a particular kernel as the cause of a change.

The H3 classifier sees a completed response, and lexical or length cues may help it predict the label. Prompt-disjoint evaluation reduces a known source of leakage. It does not rule out related wording or topic shortcuts. Decoder-state associations and prompt-ranking results do not establish a causal safety mechanism.

## Data handling

Treat generated responses and benchmark text as potentially sensitive or disturbing. Keep run directories on access-controlled storage. Prompt hashes preserve group membership, and token IDs can expose text. Scores, records, caches, model weights and activations are excluded from the preview. Git ignore patterns are a convenience. Review staged files before sharing changes.

## Licenses and attribution

The [MIT license](../LICENSE) applies to this project's software. The following resource cards describe their own terms. Check the license and access conditions for the exact revision and use case before downloading or redistributing material.

| Resource | Terms identified by provider | Use in this preview |
| --- | --- | --- |
| Qwen2.5-1.5B-Instruct [base](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [GPTQ-INT8](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8), [GPTQ-INT4](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4) | Apache-2.0 | H1 and H3 |
| Qwen2.5-3B-Instruct [base](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [GPTQ-INT8](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8), [GPTQ-INT4](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4) | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) | Review the research terms before use |
| Qwen2.5-7B-Instruct [base](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [GPTQ-INT8](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8), [GPTQ-INT4](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4) | Apache-2.0 | H1 and H3 |
| [WildGuard](https://huggingface.co/allenai/wildguard) · Allen Institute for AI | Apache-2.0 | H1 judge and inference template |
| [XSTest](https://huggingface.co/datasets/walledai/XSTest) · Röttger et al. | CC BY 4.0 for test prompts. Existing completions have separate terms. | We use the prompts and generate our own replies |
| [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) · Ji et al. | CC BY-NC 4.0 | H3 uses labeled prompt and response pairs for noncommercial research |

We link the original papers in the [methods](methodology.md). Cite the data and models you use alongside the [software citation](../CITATION.cff). This repository distributes no model checkpoints or benchmark records.
