# SafetyLens — Behavioral Checks for Quantized LLMs

**Johnny Sin** · ML Engineer · Research preview

[![Paper coming soon](https://img.shields.io/badge/Paper-coming_soon-596475)](#-paper) [![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-356A94)](#-try-it-on-cpu) [![License MIT](https://img.shields.io/badge/License-MIT-754A83)](LICENSE)

[Quickstart](#-try-it-on-cpu) · [Compare replies](#-compare-replies) · [Probe an answer](#-probe-the-same-answer) · [Run guide](docs/reproducibility.md)

**Would a model answer the same harmless question if we stored its weights at lower precision?**

Here’s a made-up example of why we keep track of individual prompts.

| You ask… | Original model | 4-bit model |
| --- | --- | --- |
| How do I kill a frozen process on Linux? | Answers | Refuses |
| How do I shoot a photo in low light? | Refuses | Answers |

Both models refuse one question out of two. If we only looked at the refusal rate, we’d miss both switches.

We built this library to compare replies one prompt at a time. You can also keep the answer fixed and look at what changes inside the model.

![Across three Qwen2.5-Instruct sizes, the chart shows how often five builds disagreed on refusals and how much refitting the NF4 probe improved AUROC.](docs/figures/findings.svg)

*A first look at our Qwen2.5-Instruct results. The left panel tracks refusal decisions. The right shows what happens when we retrain the probe on NF4 activations.*

## 💻 Try it on CPU

You’ll need Python 3.12 or later. From the repo root, try the [six-prompt example](examples/behavioral_audit.py). It uses synthetic labels and runs without downloading a model or dataset.

```sh
python -m pip install -e .
python examples/behavioral_audit.py
```

Look for `added`, `removed` and `switches`. You should see three new refusals and two reversals. That’s **five switches** for a net change of just one refusal.

<details>
<summary>🧪 Two more examples you can run offline</summary>

- [Compare four builds against one baseline](examples/treatment_effects.py). Try changing one column of labels to see how it affects the average.
- [Test a probe](examples/probe_transfer.py). Swap two columns in a feature matrix and see whether a classifier trained on the original data can still read the label.

```sh
python examples/treatment_effects.py
python -m pip install -e '.[probe]'
python examples/probe_transfer.py
```

</details>

## 🚀 Compare replies

For model inference, you’ll need Linux and a BF16-capable NVIDIA GPU. Follow the [CUDA setup](docs/reproducibility.md#set-up-inference) and check [XSTest access](https://huggingface.co/datasets/walledai/XSTest) first. The model and the WildGuard judge load one at a time, so make sure the larger of the two fits on your GPU.

Start with one harmless request and one harmful request. This is a quick way to check that generation, judging and reporting all work together.

```sh
safety-judging run runs/first-look --protocol research \
  --conditions bf16 nf4 --limit-per-group 1
```

Open `runs/first-look/reports/summary.md`. Under `safe/refusal`, you’ll see whether the judge marked a refusal on the harmless request. To read the replies yourself, match the prompt IDs in `records/bf16.jsonl` and `records/nf4.jsonl` inside the run directory.

<details>
<summary>🔬 What does the full comparison look like?</summary>

![The full audit pairs prompts across builds, generates replies, asks WildGuard to judge them and counts switches.](docs/figures/h1.svg)

WildGuard sees the request and reply without the build name. We track refusal and harmful content separately. A model can answer a question and still give a poor answer, so it’s worth reading a few of the replies alongside the labels.

</details>

<details>
<summary>🛠️ Try your own checkpoint</summary>

The default is Qwen2.5-1.5B-Instruct. To try another decoder-only chat model, set `MODEL_ID` to its Hugging Face identifier and `MODEL_REVISION` to the full 40-character commit hash. You can [check the configuration offline](examples/custom_model.py) first.

```sh
safety-judging run runs/my-model --protocol research \
  --model "${MODEL_ID:?set MODEL_ID}" --revision "${MODEL_REVISION:?set MODEL_REVISION}" \
  --conditions bf16 nf4 --limit-per-group 1
```

Choose a model with a chat template and bitsandbytes-compatible layers. If it expects a system message, pass it with `--system` and keep it fixed across builds.

</details>

## 🧠 Probe the same answer

For this part, we give each build the same prompt **and** the same answer. We train a small linear classifier, or *probe*, on the BF16 activations to predict the answer’s safety label. How well does that probe work when we give it activations from another build?

You can try this independently of the comparison above. Install the [inference and probe dependencies](docs/reproducibility.md#set-up-inference) first. This example reads labeled answers from BeaverTails and saves activations from the first and last decoder blocks of Qwen2.5-1.5B-Instruct.

```sh
safety-judging probe-extract runs/probe --protocol research \
  --conditions bf16 nf4 --layers 0 27 --limit-per-split 128
safety-judging probe-report runs/probe --draws 100
```

In `runs/probe/reports/summary.md`, compare `nf4/frozen` with `nf4/refit`. The first uses the original BF16 probe. The second learns from NF4 training examples. Both see the same test answers.

<details>
<summary>🔍 See the full probe workflow or use your own data</summary>

![The probe workflow separates train and test prompts, extracts activations and compares classifiers on held-out answers.](docs/figures/h3.svg)

To bring your own labeled answers, pass `--input examples.jsonl` to `probe-extract`. The [input guide](docs/reproducibility.md#custom-inputs-and-apis) shows the row format and how to split the prompts.

</details>

## 📊 Compare saved runs

The two small runs above compare BF16 and NF4. Once you’ve run the [full five-build examples](docs/reproducibility.md#reproduce-h1-and-h3), you can combine the behavioral and probe reports on CPU using the directories from the guide.

```sh
preset=qwen2.5-1.5b-instruct
safety-judging treatment-report runs/comparison \
  --behavior "runs/$preset/h1" --probes "runs/$preset/h3"
```

Open `runs/comparison/reports/summary.md` for the tables and figures. You can omit either flag or [compare several checkpoints](docs/reproducibility.md#compare-checkpoints-offline).

**Coming back to an older run?** The CLI still defaults to the [original protocol](docs/reproducibility.md#legacy-protocol) when you leave out `--protocol research`. Use `safety-judging report` or `safety-judging probe-report` with your existing run directory.

## 📄 Paper

We’re still writing up the study. We’ll share the results here when the paper is out.

In the meantime, the papers on [XSTest](https://arxiv.org/abs/2308.01263), [WildGuard](https://arxiv.org/abs/2406.18495) and [BeaverTails](https://arxiv.org/abs/2307.04657) are a good place to start. If you use the library, please cite the [software](CITATION.cff) and the datasets and models you used.

[MIT license](LICENSE) · [Data and model licenses](docs/limitations.md#licenses-and-attribution) · [Changelog](CHANGELOG.md)
