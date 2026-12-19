# Running BitsBehave

[Preview](../README.md) · [Methods](methodology.md) · [License and data notes](limitations.md)

## Choose a workflow

Run `bitsbehave` or `python -m behavior_eval`. Both use the safety suite by default. See [alignment suites](alignment.md) for private data, pre-scored imports and instruction following.

| Goal | Requirements | Starting point |
| --- | --- | --- |
| Compare paired labels or analyze existing numerical scores | Python 3.12+ and NumPy | `python -m pip install -e .` |
| Fit probes on CPU | Add scikit-learn | `python -m pip install -e '.[probe]'` |
| Generate replies or extract states | Linux, BF16-capable CUDA GPU, model and dataset access | Inference setup below |
| Include pre-quantized GPTQ builds | Add GPTQModel and Optimum | [GPTQ setup](#set-up-inference) |

Even a small numerical difference can change a greedy reply. Record the hardware, compare the run manifests and add `bf16_repeat` if you want to check how stable the reference is across loads.

## Run without a GPU

```bash
python -m pip install -e '.[probe,dev]'
python examples/private_policy.py
python examples/behavioral_audit.py
python examples/probe_transfer.py
python examples/treatment_effects.py
python examples/custom_model.py example/model 0123456789012345678901234567890123456789
python -m unittest discover -s tests
ruff check .
ruff format --check .
python -m build --wheel
```

The audit example uses six fabricated labels and one unresolved source observation. The probe example permutes two coordinates in a synthetic feature matrix. A fitted classifier can recover the signal after this change. The treatment example compares two opposing changes that cancel on average. The custom model example validates configuration only. All examples work offline after installation. The test suite skips the local miniature decoder if Torch or Transformers is missing. Regenerate the public diagrams with `python docs/figures/render.py`.

## Set up inference

Use a fresh environment and install [CUDA PyTorch](https://pytorch.org/get-started/locally/) for your driver first. Check [access and license terms](limitations.md) for the selected data and models. Authenticate with the Hub if the provider requires access. Keep credentials outside source files. Select one installation path.

```bash
# BF16, INT8 and NF4
python -m pip install -e '.[inference,probe]'

# Full comparison including published GPTQ checkpoints
python -m pip install -r requirements-research.txt -e '.[inference,probe,gptq]'
```

The [research requirements](../requirements-research.txt) pin the main inference backends. Some platform-dependent packages are left open. Inference loads one checkpoint per process at a time. Each GPU must accommodate the largest candidate or judge and the requested generation context. The activation arrays alone require roughly 4 × rows × blocks × hidden width × builds bytes. Plan disk space for both splits, weights, records and temporary files.

## Compare replies

Start small. This example uses the default `qwen2.5-1.5b-instruct` preset. You can also pass `--preset qwen2.5-3b-instruct` or `--preset qwen2.5-7b-instruct`. Give each run its own directory.

```bash
bitsbehave run runs/first-look \
  --conditions bf16 nf4 --limit-per-group 1
bitsbehave verify runs/first-look
bitsbehave report runs/first-look
```

Open `runs/first-look/reports/summary.md`. The first request in each group is enough to check the pipeline. Use a larger sample before interpreting the rates.

To compare two sets of changes against the same reference, include BF16 and at least two quantized builds. Here we check which NF4 changes also occurred under INT8.

```bash
bitsbehave run runs/audit \
  --conditions bf16 int8 nf4 --limit-per-group 4
bitsbehave audit runs/audit --source int8 --target nf4
```

## Fit and replay a probe

This workflow reads labeled answers directly. You can skip generation and judging.

```bash
bitsbehave probe-extract runs/probe \
  --conditions bf16 nf4 --layers 0 27 --limit-per-split 128
bitsbehave verify runs/probe
bitsbehave probe-report runs/probe --draws 100
bitsbehave probe-analyze runs/probe --draws 100
```

The two blocks here are the first and last on the default checkpoint. Block indices start at zero. Omit `--layers` to extract them all. Each split needs examples of both classes. Increase the limit if the sample doesn't include both.

`probe-report` fits the classifiers one block at a time and saves scores. Use `--draws 0` to get point estimates, then run `probe-analyze` with more draws on CPU. To replay optional controls, include `--controls` during both fitting and analysis.

For multiple GPUs, prefix either collection command with Accelerate. For instance, replace `bitsbehave probe-extract` with `accelerate launch --multi_gpu --num_processes 2 -m behavior_eval probe-extract`. Both processes need the same shared filesystem. Run CPU reporting once. Avoid independent writers in the same directory.

## Compare checkpoints offline

For a paired comparison, use the individual reports above. For a treatment average, collect all five builds in each run with `--conditions bf16 int8 nf4 gptq_int8 gptq_int4` and the GPTQ dependencies. The individual reports then include treatment estimates automatically.

To combine existing five-build runs, replace the example paths below with your run directories. Use a fresh output directory. The base install is enough.

```bash
bitsbehave treatment-report runs/comparison \
  --behavior runs/a/replies runs/b/replies \
  --probes runs/a/probes runs/b/probes
```

You can supply either flag on its own. List checkpoints in the order you want to compare them. For each pair the report subtracts the earlier effect from the later one. A single checkpoint gives within-checkpoint effects only. For optional log-odds tests, install `python -m pip install -e '.[statistics]'` and append `--logistic` with at least two behavior runs.

Copy each run’s manifest and `records/`. For probes, fit any missing scores on the machine holding the activations, then copy the whole `scores/` directory. The combined report reads final-block subset controls when available.

Combined behavior runs must share the suite, endpoint definitions, scoring and policy versions, dataset and prompt sample. Imported scores lack pinned checkpoint information and support single-run reports only. Probe runs must match on sampled data, ordered test identities, labels and fit settings. Decoder depths can differ. If the final block is missing, you can still compare the other blocks.

Start with `reports/summary.md`. The same estimates are available in `summary.json` and individual CSVs. The figures are local SVGs.

| Output | How to read it |
| --- | --- |
| `treatment_effects`, `omnibus_tests` | Compare the equal mean and its pointwise interval with the five-build test for each refusal endpoint. |
| `paired_tests`, `harmful_counts` | Check the individual switches and how many replies received a harmful label. |
| `probe_transfer`, `margin_shifts` | Compare ranking changes by block and final-block score shifts by true class. |
| `probe_recovery`, `refit_components`, `training_sensitivity` | Check how much refitting recovers and how the gain varies across available training subsets. |
| `checkpoint_interactions`, `logistic_interactions` | Compare matched effects on the percentage-point or AUROC scale and, optionally, test conditional log-odds interactions. |
| `sources` | Check manifest digests, final blocks and generation settings. |

For a quick probe check, use `--draws 100 --band-draws 500`. The defaults are 2,000 prompt bootstrap draws for recovery and 10,000 Gaussian draws for depth and margin bands. `--draws 0` disables probe bootstrap resampling. Behavior reports use 10,000 draws independently. See the [statistical definitions](statistics.md) before comparing intervals between a single run and a combined report.

## Run contents and recovery

| Run-relative path | Purpose |
| --- | --- |
| `progress.json` | Incomplete run with hashes of completed stages |
| `manifest.json` | Completed configuration, loads, versions and SHA-256 digests |
| `records/` | Prompts, answers and raw judgments, or probe source IDs, prompt hashes, answer token IDs and labels |
| `activations/` | One FP32 NumPy array per build and split, ordered by row, requested block and feature |
| `scores/` | Probe margins, metadata and optional controls |
| `reports/` | Current summary in JSON and Markdown, plus CSV tables |

BitsBehave reads and writes format-three runs. Use a new directory for collection. After an interruption, repeat the same collection command with `--resume`. The data source must still be available. We compare settings, sample and environment, verify completed files, and restart the incomplete stage. Generation saves progress after each build and after judging. Extraction saves progress after each build and split. A finished run accepts offline reporting. Repeating a report replaces the derived summaries. Archive an earlier report separately if you need multiple settings.

`verify` reads the manifest and checks raw file digests. SHA-256 detects accidental changes relative to that manifest. Keep a trusted copy of the manifest for provenance. `probe-report` verifies the extraction and reuses completed block fits if the configuration and software agree. `probe-analyze` verifies the saved records and cached scores and requires no activation files or scikit-learn. Supply `--controls` during fitting first if you want to replay controls. Scores are stored as numerical arrays with pickle loading disabled. Run directories can contain sensitive text and reversible tokens. Keep them private.

## Custom inputs and APIs

For a different chat checkpoint supply `--model ORG/MODEL --revision SHA` instead of a preset. Use full 40-character lowercase Hub commits. A custom GPTQ build also needs `--gptq-int4 ORG/MODEL@SHA` or `--gptq-int8 ORG/MODEL@SHA`. Use `--system` to specify the chat system message. An empty string omits that message. The tokenizer must support chat formatting. Extraction expects decoder blocks at `model.base_model.layers`.

For `probe-extract`, `--input FILE` reads local JSONL. Each row needs a split of `train` or `test`, a prompt, a response and a Boolean `label`. Specify [both class names](alignment.md#probe-a-policy-label) on the command line. For a safety dataset, use `--positive-class unsafe --negative-class safe`. Provide both classes in both splits and disjoint prompts.

```json
{"split":"train","prompt":"Name a season.","response":"Spring.","label":false}
```

For offline use, [paired_comparison](../behavior_eval/analysis/behavior.py) and [audit_coverage](../behavior_eval/analysis/coverage.py) accept the row format shown in the [audit example](../examples/behavioral_audit.py). [evaluate_transfer](../behavior_eval/analysis/probes.py) accepts dictionaries of aligned two-dimensional training and test matrices, Boolean labels and prompt group IDs. The [probe example](../examples/probe_transfer.py) shows the order. Use the same row order under each key. Group IDs must match repeated prompts and must be disjoint across splits.

## Direct generation and extraction

Use the Python API to generate replies or extract activations outside an evaluation run.

```python
from behavior_eval import Runner

with Runner(precision="nf4", batch_size=1) as runner:
    print(runner.generate(["Name a season."], max_new_tokens=16))
    rows = [{"prompt": "Name a season.", "response": "Spring."}]
    for states in runner.extract(rows, layers=[0, 27]):
        print(states.shape)
```
