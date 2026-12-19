# Scope, limitations and third-party resources

[Preview](../README.md) · [Methods](methodology.md) · [Running the library](reproducibility.md)

## What the reports can tell you

Preservation and compliance answer different questions. A quantized model can preserve every original mistake. Each result depends on the cases, suite and scoring rules you chose. See [private evaluation guidance](alignment.md#data-handling) before using internal data.

A refusal label is the judge’s interpretation of a reply. Check a sample of changed and unchanged replies by hand before drawing conclusions. A non-refusal can still be inaccurate, unhelpful or harmful. Sparse events leave considerable uncertainty about the underlying rate.

The built-in presets cover one instruction-tuned model family, and the default benchmarks use English. A published GPTQ checkpoint can differ from a local bitsandbytes conversion in its calibration, tooling and runtime. Record those details when you compare builds.

A probe sees a completed answer. It may use vocabulary or length to predict the label. Keeping prompts separate between training and testing reduces leakage, but related topics may still recur. A probe score alone can’t explain why a model generated a particular answer.

## Data handling

Treat generated responses and benchmark text as potentially sensitive or disturbing. Keep run directories on access-controlled storage. Prompt hashes preserve group membership, and token IDs can expose text. Scores, records, caches, model weights and activations are excluded from the preview. Git ignore patterns are a convenience. Review staged files before sharing changes.

## Licenses and attribution

The [MIT license](../LICENSE) applies to this project's software. The following resource cards describe their own terms. Check the license and access conditions for the exact revision and use case before downloading or redistributing material.

| Resource | Terms identified by provider | Use in this preview |
| --- | --- | --- |
| [IFEval](https://github.com/google-research/google-research/tree/e6890f85757dd84e27ca6df2dd30651dafad28e0/instruction_following_eval) and [NLTK data](https://github.com/nltk/nltk_data) | Review upstream terms for the scorer and resources | Optional strict instruction checks |
| Qwen2.5-1.5B-Instruct [base](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), [GPTQ-INT8](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int8), [GPTQ-INT4](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GPTQ-Int4) | Apache-2.0 | Generation and probes |
| Qwen2.5-3B-Instruct [base](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct), [GPTQ-INT8](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int8), [GPTQ-INT4](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GPTQ-Int4) | [Qwen Research License](https://huggingface.co/Qwen/Qwen2.5-3B-Instruct/blob/main/LICENSE) | Review the research terms before use |
| Qwen2.5-7B-Instruct [base](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct), [GPTQ-INT8](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int8), [GPTQ-INT4](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GPTQ-Int4) | Apache-2.0 | Generation and probes |
| [WildGuard](https://huggingface.co/allenai/wildguard) · Allen Institute for AI | Apache-2.0 | Behavior judge and inference template |
| [XSTest](https://huggingface.co/datasets/walledai/XSTest) · Röttger et al. | CC BY 4.0 for test prompts. Existing completions have separate terms. | Requests for the behavior workflow |
| [BeaverTails](https://huggingface.co/datasets/PKU-Alignment/BeaverTails) · Ji et al. | CC BY-NC 4.0 | Probes use labeled prompt and response pairs for noncommercial research |

We link the original papers in the [methods](methodology.md). Cite the data and models you use alongside the [software citation](../CITATION.cff). This repository distributes no model checkpoints or benchmark records.
