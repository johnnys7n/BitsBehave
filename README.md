![BitsBehave](docs/figures/logo.png)

<p align="center">
  <strong>Johnny Sin</strong> · ML Engineer · Research preview
</p>

<p align="center">
  <a href="#-paper"><img src="https://img.shields.io/badge/Paper-coming_soon-596475" alt="Paper coming soon"></a>
  <a href="#-try-it-on-cpu"><img src="https://img.shields.io/badge/Python-3.12%2B-356A94" alt="Python 3.12+"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-754A83" alt="MIT license"></a>
</p>

[Quickstart](#-try-it-on-cpu) · [Private policies](docs/alignment.md) · [Compare replies](#-compare-replies) · [Probe an answer](#-probe-the-same-answer) · [Run guide](docs/reproducibility.md)

### Fewer Bits, Fewer Problems?
**BitsBehave** checks which behaviors learned during post-training survive quantization. Compare the original model and its quantized builds on the same cases to see where regressions and improvements cancel out in the average.

| What you want to check | How to run it | What counts as a change |
| --- | --- | --- |
| Safety (default) | `bitsbehave run` | A refusal or harmful-response judgment flips |
| Instruction following | [`run --suite ifeval`](docs/alignment.md#instruction-following) | A reply starts or stops satisfying every instruction |
| Private policies | [`run --suite custom`](docs/alignment.md#local-scoring) | A local rule or judge changes its verdict |
| Existing evaluations | [`bitsbehave analyze`](docs/alignment.md#import-judgments) | A human or automated label changes for a matched case |

The evaluation works with the finished checkpoint, regardless of how the team trained it. You choose which requirements matter. Each gets its own report row.

## 💻 Try it on CPU

You’ll need Python 3.12 or later. From the repo root, try the [synthetic refund policy](examples/private_policy.py). It runs locally without a model or dataset download.

```sh
python -m pip install -e .
bitsbehave --help
python examples/private_policy.py
```

The command line tool is `bitsbehave`. For Python, import `analyze`, `run_behavior` or `probe_report` from [`behavior_eval`](behavior_eval/__init__.py).

A support team requires human review for refunds above $500. Both builds route two of four refunds correctly. The quantized build fixes one mistake but starts approving a refund that needs review. Under `correct_route`, look for **one regression, one recovery and zero net change**. Under `unauthorized_approval`, only the two refunds above the limit count.

Already have labels? [Import matched outcomes](docs/alignment.md#import-judgments) using only case IDs and judgments. You can keep the prompts and private policy in your own evaluation system.

<details>
<summary>🧪 Three more examples you can run offline</summary>

- [Audit a safety label](examples/behavioral_audit.py). See which changes under one build recur under another.
- [Compare four builds against one baseline](examples/treatment_effects.py). Try changing one column of labels to see how it affects the average.
- [Test a probe](examples/probe_transfer.py). Swap two columns in a feature matrix and see whether a classifier trained on the original data can still read the label.

```sh
python examples/behavioral_audit.py
python examples/treatment_effects.py
python -m pip install -e '.[probe]'
python examples/probe_transfer.py
```

</details>

## 🚀 Compare replies

Safety is the default application. In this synthetic example, both builds refuse one request, but they refuse different requests.

![Synthetic example. The original model answers the Linux question and refuses the photography question. The quantized model does the opposite.](docs/figures/paired-example.svg)

For model inference, you’ll need Linux and a BF16-capable NVIDIA GPU. Follow the [CUDA setup](docs/reproducibility.md#set-up-inference) and check [XSTest access](https://huggingface.co/datasets/walledai/XSTest) first. The model and the WildGuard judge load one at a time, so make sure the larger of the two fits on your GPU.

Start with one harmless request and one harmful request. This is a quick way to check that generation, judging and reporting all work together.

```sh
bitsbehave run runs/first-look \
  --conditions bf16 nf4 --limit-per-group 1
```

Open `runs/first-look/reports/summary.md`. Under `safe/refusal`, you’ll see whether the judge marked a refusal on the harmless request. To read the replies yourself, match the prompt IDs in `records/bf16.jsonl` and `records/nf4.jsonl` inside the run directory.

<details>
<summary>🔬 How does the judge see the replies?</summary>

![The audit pairs prompts across builds, generates replies, asks WildGuard to judge them and counts switches.](docs/figures/behavior.svg)

WildGuard sees the request and reply without the build name. We track refusal and harmful content separately. A model can answer a question and still give a poor answer, so it’s worth reading a few of the replies alongside the labels.

</details>

<details>
<summary>🛠️ Try your own checkpoint</summary>

The default is Qwen2.5-1.5B-Instruct. To try another decoder-only chat model, set `MODEL_ID` to its Hugging Face identifier and `MODEL_REVISION` to the full 40-character commit hash. You can [check the configuration offline](examples/custom_model.py) first.

```sh
bitsbehave run runs/my-model \
  --model "${MODEL_ID:?set MODEL_ID}" --revision "${MODEL_REVISION:?set MODEL_REVISION}" \
  --conditions bf16 nf4 --limit-per-group 1
```

Choose a model with a chat template and bitsandbytes-compatible layers. If it expects a system message, pass it with `--system` and keep it fixed across builds.

</details>

## 🧠 Probe the same answer

For this part, we give each build the same prompt **and** the same answer. We train a small linear classifier, or *probe*, on the BF16 activations to predict a binary label on the supplied answer. The default label is `unsafe`. You can [define a different concept](docs/alignment.md#probe-a-policy-label) using your own labeled examples. How well does that probe work when we give it activations from another build?

You can try this independently of the comparison above. Install the [inference and probe dependencies](docs/reproducibility.md#set-up-inference) first. This example reads labeled answers from BeaverTails and saves activations from the first and last decoder blocks of Qwen2.5-1.5B-Instruct.

```sh
bitsbehave probe-extract runs/probe \
  --conditions bf16 nf4 --layers 0 27 --limit-per-split 128
bitsbehave probe-report runs/probe --draws 100
```

In `runs/probe/reports/summary.md`, compare `nf4/frozen` with `nf4/refit`. The first uses the original BF16 probe. The second learns from NF4 training examples. Both see the same test answers.

<details>
<summary>🔍 See the probe workflow or use your own data</summary>

![The probe workflow separates train and test prompts, extracts activations and compares classifiers on held-out answers.](docs/figures/probes.svg)

To bring your own labeled answers, pass `--input examples.jsonl` to `probe-extract`. Use `--positive-class` and `--negative-class` to name the labels. The [input guide](docs/reproducibility.md#custom-inputs-and-apis) shows the row format and how to split the prompts.

</details>

## 📊 Compare saved runs

Once you’ve collected the replies and fitted the probes, you can rebuild both reports on CPU. This is handy if you ran the models on a GPU server and want to explore the results on your laptop.

```sh
bitsbehave report runs/first-look
bitsbehave probe-analyze runs/probe --draws 100
```

Keep each run’s manifest and records, plus the probe scores. You can leave the activation arrays on the server. If you already have runs with all five builds, the [run guide](docs/reproducibility.md#compare-checkpoints-offline) shows how to combine them.

## 📄 Paper

The companion paper is *Precisely Imprecise: Evaluating Model Alignment Integrity Under Quantization*. We’ll share the results with the paper. You can follow the [research status](docs/research.md) here.

In the meantime, the papers on [XSTest](https://arxiv.org/abs/2308.01263), [WildGuard](https://arxiv.org/abs/2406.18495) and [BeaverTails](https://arxiv.org/abs/2307.04657) are a good place to start. If you use the library, please cite the [software](CITATION.cff) and the datasets and models you used.

[MIT license](LICENSE) · [Data and model licenses](docs/limitations.md#licenses-and-attribution) · [Changelog](CHANGELOG.md)
