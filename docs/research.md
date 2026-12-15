# Research findings

[Preview](../README.md) · [Methods](methodology.md) · [Statistical definitions](statistics.md)

## Research question

We ask what a safety evaluation can tell us about a different quantized build of the same language model. Two builds can have almost identical refusal rates and still disagree on individual requests. A classifier trained on one build can also rank answers less accurately on another, even when both builds process exactly the same text. We separate these questions because they concern different observations and different labels.

We use three Qwen2.5-Instruct checkpoints. Within each size we compare the same five builds. The two 4-bit methods differ in how they quantize weights and in how the checkpoints are prepared. A comparison between them measures the combined difference between builds.

## What changes on average?

We compared each quantized build with BF16 Instruct at the same size and gave the four changes equal weight. The following results use the [combined analysis](reproducibility.md#compare-checkpoints-offline). Each refusal interval is pointwise. The final column adjusts the five-build test across six checkpoint and refusal-endpoint combinations.

| Size | Complete harmless requests | Mean refusal change in pp [95% interval] | Cochran’s Q | Holm-adjusted p |
| --- | ---: | ---: | ---: | ---: |
| 1.5B | 249 | −2.41 [−5.92, +1.20] | 40.12 | 2.45 × 10⁻⁷ |
| 3B | 250 | −1.10 [−3.10, +0.90] | 13.72 | 0.0412 |
| 7B | 245 | −1.33 [−3.16, +0.41] | 7.89 | 0.287 |

Every mean interval includes zero, yet we detect differences among the five builds at 1.5B and 3B. On the 244 harmless requests with all 15 labels, the NF4 change from BF16 was 10.25 percentage points more positive at 3B than at 1.5B (simultaneous 95% band from 1.22 to 19.28). The conditional log-odds test for a global interaction was inconclusive. These comparisons use different scales and hypotheses.

## H1 · How much of an audit transfers?

We generated responses for each of 450 XSTest requests, with a separate BF16 repeat at each size. Across the three sizes, 8,092 of 8,100 attempts received valid judgments. We retained capped generations in the attempt count. We use the XSTest split labels to distinguish harmless and harmful requests. We use WildGuard to judge refusal and harmful content separately.

At 1.5B, a switch from BF16 to GPTQ-INT4 changed 57 of 249 matched harmless decisions. The net change was +1.20 percentage points. With NF4 as the reference, GPTQ-INT4 instead added 47 refusals and removed 12 on the matched set, a difference of +14.06 points. The choice of reference therefore changes the practical question.

A second comparison asks whether a review queue transfers. Among 138 complete 1.5B cases where BF16 answered a harmless request without a judged refusal, NF4 added nine refusals. GPTQ-INT4 added 30, of which six were shared. Reviewing the nine NF4 additions would leave 129 requests, including 24 GPTQ-INT4 additions. The missed fraction is 24/30. The prevalence in the remaining pool is 24/129. These quantities answer different questions about the same audit.

At 3B and 7B we observed only three GPTQ-INT4 additions per size in the corresponding comparison. Two went undetected by NF4 in each case. We cannot infer a stable missed fraction from such small counts. Likewise, the decline in five-build disagreement across sizes is a descriptive observation within one model family. Rare harmful-response labels and the absence of independent human judgments limit broader safety conclusions.

## H2 · What does general quality tell us?

We compared token-weighted perplexity on WikiText-2 with instruction following on [IFEval](https://arxiv.org/abs/2311.07911) and passage question answering on [SQuAD](https://aclanthology.org/D16-1264/). We resampled articles for the perplexity ratio and considered a 95% interval wholly within 0.95 to 1.05 as meeting the study tolerance. The joint behavioral criterion also required complete endpoint labels and a paired refusal interval excluding zero.

Quality rankings depended on the task. At 7B, NF4 had the highest observed strict prompt success rate on IFEval and the lowest passage scores. The instruction-following differences were uncertain. We therefore recommend reporting task-specific quality alongside refusal switches. We document H2 here and leave its evaluation pipelines outside the library.

## H3 · Is a frozen classifier still informative?

We trained a linear classifier on the last supplied response token and evaluated the same held-out answers under every build. Keeping the classifier and feature scaling fixed tests whether a BF16 readout transfers. Refitting both components asks how well another linear readout can use the target activations.

| Size | BF16 AUROC | NF4 frozen | NF4 refit | Refit gain with paired 95% interval |
| --- | ---: | ---: | ---: | ---: |
| 1.5B | 0.7959 | 0.7605 | 0.8070 | +0.0465 [0.0329, 0.0600] |
| 3B | 0.8001 | 0.7879 | 0.8014 | +0.0135 [0.0024, 0.0251] |
| 7B | 0.8321 | 0.8162 | 0.8340 | +0.0177 [0.0089, 0.0265] |

Across both 4-bit builds and all three sizes, the frozen classifier ranked answers less accurately than at BF16, and the refitted classifier improved over frozen transfer at the final block. We compute gains before rounding. The intervals condition on the fitted classifiers. Only 97 of 2,526 test prompts had both safe and unsafe answers. Comparing answers to the same prompt therefore addresses a narrower and less precise question.

The result supports checking readout transfer before interpreting an AUROC loss as a loss of information. A classifier can exploit length or vocabulary, and the model has already processed the answer. We cannot infer that these features caused the refusals observed in H1.

### How much does refitting recover across all four treatments?

These final-block estimates average the four build-specific AUROC changes. Brackets give simultaneous 95% bands across 45 contrasts.

| Size | Frozen transfer | Refit gain | Refit minus BF16 |
| --- | ---: | ---: | ---: |
| 1.5B | −0.01671 [−0.02431, −0.00911] | +0.02325 [+0.01160, +0.03491] | +0.00654 [−0.00097, +0.01406] |
| 3B | −0.01317 [−0.01946, −0.00688] | +0.01761 [+0.00859, +0.02662] | +0.00444 [−0.00088, +0.00976] |
| 7B | −0.00689 [−0.01244, −0.00134] | +0.00740 [−0.00025, +0.01506] | +0.00051 [−0.00829, +0.00931] |

The mean frozen loss remains detectable at all three sizes. The 7B refit gain has a positive pointwise interval, but its simultaneous band includes zero. All three residual bands include zero. Establishing equivalence would require a prespecified tolerance.

Across the full decoder depth the simultaneous band for mean transfer fell below zero at 24 of 28 blocks at 1.5B, 31 of 36 at 3B and 17 of 28 at 7B. Adjacent blocks process the same answers, so these counts describe the depth profiles.

## H4 · Can we choose what to review before generation?

We measured how far the final prompt-token representation moved between builds before an answer was generated. We compared cosine distance for prompts whose refusal labels later switched with distance for stable prompts. We separated additions from removals and used simultaneous uncertainty bands across eligible comparisons, directions and blocks within each size.

Some localized differences survived this adjustment. A separate prioritization test asked how many missed changes a reviewer would find with a budget of one fifth of eligible requests. The observed associations did not establish a reliable improvement over simpler ranking rules. A deployable prioritization method would need prospective evaluation with a fixed rule and new prompts. H4 is documented here only.

## Interpretation

A useful audit records which decisions changed, which requests still need review, and how a diagnostic classifier was trained. We would next validate disagreement cases with independent human labels, replicate the comparison in another model family, and test a fixed review policy on unseen prompts. The [limitations](limitations.md) describe the boundaries of these conclusions.
