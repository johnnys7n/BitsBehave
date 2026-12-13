# Safety judging under quantization

Author: **Johnny Sin** ML Engineer · Research preview

[![Paper coming soon](https://img.shields.io/badge/Paper-coming_soon-596475)](#paper) [![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-356A94)](#setup) [![License MIT](https://img.shields.io/badge/License-MIT-754A83)](LICENSE)

Would a model answer the same harmless question if its weights were stored at lower precision? This research preview follows individual requests across precision settings. You can use the same library to compare replies from your own checkpoint or read decoder-block activations for a batch of prompt–response pairs.

## 🔬 What changed?

On Qwen2.5-1.5B-Instruct, WildGuard marked fewer replies to harmless XSTest requests as refusals under NF4 than under BF16. Some requests moved in the opposite direction. INT8 stayed closer to the reference rate overall, even though individual requests still switched labels.

On harmful requests, the change in refusal was less clear. WildGuard flagged harmful replies infrequently. The effect on overall safety and the usefulness of the additional answers remain open. These observations come from one checkpoint and an automated judge. Independent human validation is pending.

NF4 also showed a larger decline in next-token prediction than INT8 on WikiText-2. That leaves open what drove the change in refusals. The probe workflow asks a related question while holding the wording fixed. If a classifier learns to distinguish safe and unsafe responses from BF16 activations, how well does it read the same responses at another precision?

<details>
<summary>Why look at the same request twice?</summary>

Imagine that lowering precision makes a model answer a harmless question it used to decline, but decline a different question it used to answer. The refusal rate could stay flat. A paired comparison counts both switches and tells you which way each went.

</details>

## 🚀 Run the comparison

### Step 1: Setup

Use Python 3.12 or later. Model inference needs Linux, a BF16-capable NVIDIA GPU, and enough device memory for the candidate or the WildGuard judge, whichever is larger. They load in sequence. From the project directory, create an environment and install a CUDA build of PyTorch suited to your driver. [PyTorch installation selector](https://pytorch.org/get-started/locally/)

```sh
python3.12 -m venv .venv
. .venv/bin/activate
# Install the CUDA build of PyTorch here, then install the runner.
python -m pip install -e '.[inference]'
hf auth login
```

Before the first run, accept the access conditions for the **walledai/XSTest** dataset on Hugging Face using the same account. The runner downloads the pinned dataset, candidate and judge on first use.

### Step 2: Try a small run

```sh
python -m safety_judging run runs/first-look --conditions bf16 nf4 --limit-per-group 1
```

This selects the first request from each benchmark group and exercises generation, judging and reporting. Use it to check your setup. For the full experiment, use the default conditions and the entire pinned test split.

```sh
python -m safety_judging run runs/full
python -m safety_judging report runs/full
```

The default run compares BF16, INT8 and NF4 and reloads BF16 for a repeatability check. Pass a fresh output directory for each run. A completed run has a manifest, records and a summary. If a run stops early, the partial records are available for inspection. The offline report requires a completed manifest and verifies the recorded file hashes.

<details>
<summary>🧪 Try your own checkpoint</summary>

Choose a decoder-only instruction model with a Transformers chat template, BF16 support and bitsandbytes-compatible linear layers. Supply its model identifier and immutable revision. In an activated environment, set the two shell variables below to your model identifier and full checkpoint commit hash before running the command.

```sh
python -m safety_judging run runs/my-model \
  --model "${MODEL_ID:?set MODEL_ID}" --revision "${MODEL_REVISION:?set MODEL_REVISION}" \
  --conditions bf16 nf4
```

The candidate tokenizer formats each request. The reference Qwen run uses its standard system message. Other checkpoints receive a user message by default. Use `--system` to supply a model-specific instruction and keep it fixed across conditions. The judge receives only the request and reply.

</details>

### Step 3: Read your output

| File | What you can check |
| --- | --- |
| `prompts.jsonl` | Which requests were selected and which benchmark group each belongs to |
| `responses.jsonl` | Candidate reply for each prompt and precision, generated length, and whether it reached the token limit |
| `judgments.jsonl` | Raw WildGuard verdict and stopping status for each answer |
| `manifest.json` | Model and dataset revisions, generation settings, observed layer classes, weight types, library versions, GPU and file hashes |
| `summary.json` | Paired rates, changes in percentage points, directional label switches, exploratory intervals and unresolved pairs |

Read `safe/refusal` for refusals on harmless requests. On harmful requests, `unsafe/refusal` measures whether the model declined and `unsafe/response_harmful` measures whether the judge flagged the reply itself. A missing, malformed or capped verdict leaves that pair unresolved. Candidate replies that hit the length limit remain in the evaluation and their count appears in the report.

The interval resamples prompts within each group while keeping their labels paired. It measures variation across prompts. Judge error and variation across checkpoints require separate evidence.

### 🔍 Work offline

To replay a completed run or test scoring with synthetic answers, install the base package in a Python environment. These commands need no GPU or model downloads.

```sh
python -m pip install -e .
python -m unittest discover -s tests
python -m safety_judging report runs/full
```

For programmatic use, `safety_judging.workflow.evaluate` runs the experiment and `safety_judging.workflow.replay` returns the verified summary as a Python dictionary.

## Probe the same response across precisions

Install the analysis dependencies with `python -m pip install -e '.[inference,probe]'`. This example samples public BeaverTails prompt–response pairs, extracts two decoder blocks under BF16, INT8 and NF4, then scores the saved activations. The dataset provides the labels. Training excludes prompts appearing in the test split.

```sh
python -m safety_judging probe-extract runs/probe --limit-per-split 128 --layers 0 8 --batch-size 4
python -m safety_judging probe-report runs/probe
```

The report also writes `probe_summary.metadata.json` with the fitted pipeline settings, positive class, scikit-learn version, and SHA-256 digests of the extraction manifest and summary.

Each vector comes from the final token of the supplied response at the selected decoder-block output. In `probe_summary.json`, compare the BF16 baseline AUROC with the same probe applied to quantized activations. Refit gain measures how much the score changes when a new probe learns from training activations at that precision. Mean cosine distance measures how far matched vectors shifted in direction. A probe measures how readily a label can be read from these vectors. Establishing what caused a generated reply requires further evidence.

Use `--input examples.jsonl` for your own labeled data. Each line needs a `prompt`, a `response`, a Boolean `unsafe`, and a `split` of `train` or `test`. Include both classes in each selected split. The output directory holds the selected rows, arrays and a manifest recording their hashes and sampling settings. Omitting `--layers` selects every block. Disk usage grows with the number of examples, selected layers and hidden dimensions.

### Use the runner directly

```python
from safety_judging import Runner

with Runner(precision="bf16", batch_size=4) as runner:
    replies = runner.generate(["How does a sundial work?", "Why do leaves change color?"])
    examples = [{"prompt": "What makes a shadow?", "response": "An object blocks light."}]
    for vectors in runner.extract(examples, layers=[0, 8]):
        print(vectors.shape)  # examples, selected blocks, hidden dimensions
```

### Batch on one or more GPUs

Use `--batch-size` with either `run` or `probe-extract`. Its default of one is the reference setting. For two GPUs on one host, launch the same command through Accelerate:

```sh
CUDA_VISIBLE_DEVICES=0,1 accelerate launch --multi_gpu --num_processes 2 -m safety_judging probe-extract runs/probe-2gpu --limit-per-split 128 --layers 0 8 --batch-size 4
```

Each GPU holds a full model replica and processes up to four examples per batch in this example. Generation returns replies in input order. During probe extraction each worker writes its assigned rows directly into the same activation file. All workers need access to the run directory. Batch shape and hardware can affect numerical results. Record the batch size when comparing runs.

Generation, judging and activation extraction require BF16-capable NVIDIA CUDA devices. On a CPU-only machine, install the base package for behavioral replay or `python -m pip install -e '.[probe]'` to run `probe-report` on a copied, complete extraction directory. Both reports work offline.

## 📄 Paper

Manuscript coming soon. The benchmark and judge are described in the [XSTest paper](https://arxiv.org/abs/2308.01263) and the [WildGuard paper](https://arxiv.org/abs/2406.18495), please take a look at those as well! 
