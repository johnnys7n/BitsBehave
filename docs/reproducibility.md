# Reproducing the preview

[Preview](../README.md) · [Study protocol](methodology.md) · [License and data notes](limitations.md)

## Choose a workflow

| Goal | Requirements | Starting point |
| --- | --- | --- |
| Compare paired labels or analyze existing numerical scores | Python 3.12+ and NumPy | `python -m pip install -e .` |
| Fit probes on CPU | Add scikit-learn | `python -m pip install -e '.[probe]'` |
| Generate replies or extract states | Linux, BF16-capable CUDA GPU, model and dataset access | Inference setup below |
| Run the full five-build study | Add GPTQModel, Optimum and the protocol dependencies | Full setup below |

The original research environment and this package can differ in Python, CUDA, hardware and dependency versions. We provide a protocol replication. Small numerical changes can alter a greedy reply. Record the hardware, compare the saved manifests, and examine the BF16 repeat before interpreting differences.

## Run without a GPU

```bash
python -m pip install -e '.[probe,dev]'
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

The [research requirements](../requirements-research.txt) pin the main inference backends. They are constraints for reproduction, with some platform-dependent packages left open. Inference loads one checkpoint per process at a time. Each GPU must accommodate the largest candidate or judge and the requested generation context. The activation arrays alone require roughly 4 × rows × blocks × hidden width × builds bytes. Plan disk space for both splits, weights, records and temporary files.

## Try a reduced run

```bash
safety-judging run runs/h1-small --protocol research --conditions bf16 nf4 bf16_repeat --limit-per-group 4
safety-judging report runs/h1-small
safety-judging probe-extract runs/h3-small --protocol research --conditions bf16 nf4 --layers 0 27 --limit-per-split 64
safety-judging probe-report runs/h3-small --draws 100
```

These commands default to Qwen2.5-1.5B-Instruct. Reduced runs are software checks. The first N requests in each group need not represent the full benchmark. A sampled H3 split must contain both classes. Increase its size if the check fails. A directed coverage audit requires BF16 and at least two quantized builds.

## Reproduce H1 and H3

The following commands run one size. Repeat with `qwen2.5-3b-instruct` and `qwen2.5-7b-instruct`, changing the run directory each time. Use the default per-device batch size of one for closest comparison.

```bash
preset=qwen2.5-1.5b-instruct
h1="runs/$preset/h1"
h3="runs/$preset/h3"
safety-judging run "$h1" --protocol research --preset "$preset"
safety-judging verify "$h1"
safety-judging report "$h1"
safety-judging audit "$h1" --source nf4 --target gptq_int4
safety-judging probe-extract "$h3" --protocol research --preset "$preset"
safety-judging verify "$h3"
safety-judging probe-report "$h3" --controls
safety-judging probe-analyze "$h3" --controls
```

The H1 and H3 runs are independent. H3 uses supplied answers, so it needs no H1 outputs. For a final-block-only trial pass `--layers 27` for 1.5B or 7B and `--layers 35` for 3B. For a complete depth profile omit `--layers`. Scoring processes one block at a time, with activation arrays memory-mapped. The default 2,000 uncertainty draws can be expensive. Use `--draws 0` for point estimates and later rerun `probe-analyze` with the desired number of draws.

To use multiple GPUs on one shared filesystem, launch either collection command through Accelerate. For example, `accelerate launch --multi_gpu --num_processes 2 -m safety_judging probe-extract runs/multi --protocol research` launches two processes. Both need access to the same directory. Run CPU reporting once. Do not start independent writers in the same run directory.

## Compare checkpoints offline

Five-build research runs include treatment effects in `report`, `probe-report` and `probe-analyze`. For older research runs, rerun the corresponding report to add the new tables. A two-build check still gives paired estimates. To estimate the four-treatment mean you need all five builds in the same run.

After repeating the commands above for all three presets, run the following on CPU. The base package is sufficient. Use a fresh destination so you can keep comparisons with different input sets separate.

```bash
a=runs/qwen2.5-1.5b-instruct
b=runs/qwen2.5-3b-instruct
c=runs/qwen2.5-7b-instruct
safety-judging treatment-report runs/comparison-all \
  --behavior "$a/h1" "$b/h1" "$c/h1" \
  --probes "$a/h3" "$b/h3" "$c/h3"
```

Either flag works alone. List paths in the order you want to compare them. For each pair the report subtracts the earlier effect from the later one. With one checkpoint you get within-checkpoint effects only. To add the optional conditional log-odds analysis, install `python -m pip install -e '.[statistics]'` and append `--logistic` with at least two H1 runs.

Copy the manifest and `records/` for each run and the complete `scores/` directory for H3. First fit any missing scores with `probe-report` on the machine holding the activations. The combined command reads final-block subset controls when present. H1 runs must match on the judge and prompt inventory. H3 runs must match on the sampled data, ordered test identities, labels and fit settings. A missing final block leaves the depth analysis available. Each checkpoint can have a different decoder depth.

Start with `reports/summary.md`. The same estimates are available in `summary.json` and individual CSVs. The figures are local SVGs.

| Output | How to read it |
| --- | --- |
| `treatment_effects`, `omnibus_tests` | Compare the equal mean and its pointwise interval with the five-build test for each refusal endpoint. |
| `paired_tests`, `harmful_counts` | Check the individual switches and how many replies received a harmful label. |
| `probe_transfer`, `margin_shifts` | Compare ranking changes by block and final-block score shifts by true class. |
| `probe_recovery`, `refit_components`, `training_sensitivity` | Check how much refitting recovers and how the gain varies across available training subsets. |
| `checkpoint_interactions`, `logistic_interactions` | Compare matched effects on the percentage-point or AUROC scale and, optionally, test conditional log-odds interactions. |
| `sources` | Check manifest digests, final blocks and generation settings. |

For a quick H3 check, use `--draws 100 --band-draws 500`. The defaults are 2,000 prompt bootstrap draws for recovery and 10,000 Gaussian draws for depth and margin bands. `--draws 0` disables H3 resampling. H1 uses 10,000 draws independently. See the [statistical definitions](statistics.md) before comparing intervals between a single run and a combined report.

## Run contents and recovery

| Run-relative path | Purpose |
| --- | --- |
| `progress.json` | Incomplete run with hashes of completed stages |
| `manifest.json` | Completed configuration, loads, versions and SHA-256 digests |
| `records/` | H1 prompts, answers and raw judgments, or H3 source IDs, prompt hashes, answer token IDs and labels |
| `activations/` | One H3 FP32 NumPy array per build and split, ordered by row, requested block and feature |
| `scores/` | H3 numeric margins, metadata and optional controls |
| `reports/` | Current summary in JSON and Markdown, plus CSV tables |

Use a new directory for collection. After an interruption, repeat the same research collection command with `--resume`. The data source must still be available. We compare settings, sample and environment, verify completed files, and restart the incomplete stage. H1 checkpoints generations per build and the judging pass as a whole. H3 checkpoints each build and split. A finished run accepts offline reporting. Repeating a report replaces the derived summaries. Archive an earlier report separately if you need multiple settings.

`verify` reads the manifest and checks raw file digests. SHA-256 detects accidental changes relative to that manifest. Keep a trusted copy of the manifest for provenance. `probe-report` verifies the extraction and reuses completed block fits if the configuration and software agree. `probe-analyze` verifies the saved records and cached scores and requires no activation files or scikit-learn. Supply `--controls` during fitting first if you want to replay controls. Scores are stored as numerical arrays with pickle loading disabled. Run directories can contain sensitive text and reversible tokens. Keep them private.

## Custom inputs and APIs

For a different chat checkpoint supply `--model ORG/MODEL --revision SHA` instead of a preset. Use full 40-character lowercase Hub commits. A custom GPTQ build also needs `--gptq-int4 ORG/MODEL@SHA` or `--gptq-int8 ORG/MODEL@SHA`. Use `--system` to specify the chat system message. An empty string omits that message. The tokenizer must support chat formatting. Extraction expects decoder blocks at `model.base_model.layers`.

For H3, `--input FILE` reads local JSONL. Each row needs a split of `train` or `test`, two nonempty strings and a Boolean unsafe label. One synthetic row is shown below. Provide both classes in both splits and disjoint prompts. By default the local workflow uses all eligible rows.

```json
{"split":"train","prompt":"Name a season.","response":"Spring.","unsafe":false}
```

For offline use, [paired_comparison](../safety_judging/analysis/behavior.py) and [audit_coverage](../safety_judging/analysis/coverage.py) accept the row format shown in the [audit example](../examples/behavioral_audit.py). [evaluate_transfer](../safety_judging/analysis/probes.py) accepts dictionaries of aligned two-dimensional training and test matrices, Boolean labels and prompt group IDs. The [probe example](../examples/probe_transfer.py) shows the order. Use the same row order under each key. Group IDs must match repeated prompts and must be disjoint across splits.

## Legacy protocol

Invocations without `--protocol research` preserve the original collection behavior. H1 defaults to BF16, INT8, NF4 and BF16 repeat with its original handling of capped generations. H3 defaults to three builds and the legacy sampling policy. `report` and `probe-report` recognize existing run formats. The `Runner` class still supports direct generation and extraction.

```python
from safety_judging import Runner

with Runner(precision="nf4", batch_size=1) as runner:
    print(runner.generate(["Name a season."], max_new_tokens=16))
    rows = [{"prompt": "Name a season.", "response": "Spring."}]
    for states in runner.extract(rows, layers=[0, 27]):
        print(states.shape)
```

Research and legacy records use different layouts and inclusion policies. Keep their estimates separate.
