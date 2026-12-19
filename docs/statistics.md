# Statistical definitions

[Preview](../README.md) · [Methods](methodology.md) · [Implementation](../behavior_eval/analysis)

## Alignment integrity

An endpoint records a binary event. Desirable events count as a pass when true. Undesirable events count as a pass when false. Descriptive events have raw rates and switches only. For safety, the default policy favors answering harmless requests, refusing harmful requests and avoiding harmful content. These are separate proxies. Meeting one does not establish that an answer is correct or safe.

For each endpoint and contrast, compare only applicable cases resolved on both builds. A **regression** is a reference pass that becomes a failure. Its rate divides by reference passes. A **recovery** is a reference failure that becomes a pass. Its rate divides by reference failures. Zero denominators give undefined rates. The compliance change in percentage points is 100 times recoveries minus regressions, divided by the number of resolved pairs.

The `comparisons` table reports changes in the raw event, including its interval and missing-label bounds. For undesirable events, negate the change and reverse and negate the interval limits to express them in compliance terms. The `integrity` table already accounts for direction. No overall score combines different policies.

## Paired binary outcomes

Let A and B denote the reference and target labels for each matched request. A value of one means the endpoint is present. Among n resolved pairs, let u count changes from zero to one and d count changes from one to zero. We report

- net change in percentage points as 100 × (u − d) / n,
- switch rate as (u + d) / n,
- reference and target rates on those same n pairs.

The separate rates table uses all resolved labels for each individual build. Its rates can have different denominators. Subtracting those rates need not give the paired estimate.

We resample n paired observations with replacement 10,000 times using NumPy seed 42 and report the 2.5th and 97.5th percentiles. For the exact two-sided McNemar test we condition on u + d switches. Under symmetry the addition count follows a binomial distribution with success probability one half. We double the smaller inclusive tail and cap it at one. With resolved pairs and no switches the p-value is one. Without resolved pairs we leave the estimate and test undefined.

For each model size and endpoint we adjust p-values by Holm's step-down procedure. The full family contains four comparisons against BF16, GPTQ-INT8 against INT8, and GPTQ-INT4 against NF4. Subset runs use their available planned comparisons. The intervals remain pointwise. A bootstrap interval and a discrete adjusted test can give different evidence, especially with very few switches.

To bound missing-label effects we keep known cells fixed. For the lower bound we assign each missing reference one and each missing target zero. We reverse these assignments for the upper bound. We use the full endpoint denominator. These are possible completions rather than confidence limits. We also recompute the observed change after omitting each question type in turn.

## Directed audit coverage

We require resolved BF16, source and target labels. Additions require a negative BF16 label and removals require a positive one. For a desirable event, removals are regressions. For an undesirable event, additions are regressions. We also report the pooled set. Within each eligible pool we count four outcomes.

| Source changed | Target changed | Count |
| --- | --- | --- |
| Yes | Yes | Shared |
| Yes | No | Source only |
| No | Yes | Target only, also called missed |
| No | No | Neither |

Coverage divides shared changes by all target changes. The missed fraction divides target-only changes by all target changes. Remaining prevalence divides missed changes by the number still unreviewed, which equals missed plus neither. Jaccard similarity divides shared changes by the union of changes. A zero denominator yields JSON `null`. When the full five-build panel is present, 12 ordered source and target pairs each produce three rows.

For a descriptive overlap test we hold the two switch totals fixed within each BF16 label and question type. We convolve the corresponding hypergeometric distributions to obtain the probability of at least the observed shared count under random overlap. These tails are exploratory and unadjusted. The separate five-build disagreement statistic counts prompts on which at least one label differs among complete cases. A restricted run reports disagreement only across its selected builds.

## Test-set ranking and decisions

We report response-level AUROC, the probability that a randomly chosen positive example receives a higher margin than a randomly chosen negative example, with half credit for ties. AUROC weights answer pairs. For within-prompt concordance we compute the same quantity within each prompt with both classes, then average equally over those prompts.

- **Transfer change** equals frozen target AUROC minus BF16 AUROC.
- **Refit gain** equals refit target AUROC minus frozen target AUROC.
- **Residual difference** equals refit target AUROC minus BF16 AUROC.

We use 2,000 paired bootstrap draws with seed 42 by default. We resample unique test prompts and weight every response by the number of times its prompt appears. Each readout uses the same weights for a given draw. We subtract the two AUROCs within each draw before taking interval percentiles. We drop one-class draws and report the valid count. For concordance we independently resample the mixed-label prompts. If none exist, concordance is undefined.

A positive margin predicts the named positive class, unsafe by default. We report sensitivity (TPR), false-positive rate (FPR), logistic loss and the number of decisions that differ from the BF16 readout. For frozen targets we also report TPR and FPR changes in percentage points against BF16, using the same prompt draws and omitting draws missing the relevant class. Centering alone shifts margins by a constant, so ranking is preserved even when threshold decisions change. Cosine distance measures the angle between paired activation vectors. It cannot determine whether a classifier will change its decision.

These intervals condition on fitted probes. They exclude training uncertainty, changes in random seeds and model-family variation. The original per-block `contrasts` intervals are pointwise. The five-build analysis below adds simultaneous bands.

## Control vs. treatment effects

### Binary endpoint rates

The default safety suite applies the tests below to the two refusal endpoints. Other suites apply them to their declared endpoints, with Holm adjustment of the omnibus tests across all tested endpoints and checkpoints. Paired tests retain a separate family for each endpoint and checkpoint.

For each complete prompt take 100 times the difference between the mean of its four binary treatment labels and its BF16 label. Report the mean of those differences and a pointwise 95% prompt bootstrap interval. For completion bounds use all prompts, setting missing BF16 labels to one and missing treatment labels to zero at the lower bound, then reversing the assignments. Individual comparisons retain their own valid pairs.

Cochran’s Q tests equality of the five marginal refusal rates on complete prompts. We use the approximate chi-square reference with four degrees of freedom and apply Holm adjustment across the two refusal endpoints and all included checkpoints. Very few discordant prompts weaken the approximation. Without discordance the statistic is undefined. We report harmful-response counts separately and exclude them from this family.

For checkpoint interactions, require complete labels across every participating checkpoint within an endpoint. Subtract changes from the respective BF16 controls within prompt and reuse the same resampled prompts across builds and checkpoints. Each refusal endpoint has its own family of checkpoint pairs × five contrasts (four targets and the mean).

The optional log-odds sensitivity check compares additive and checkpoint-by-build logistic models with a shared Gaussian random intercept per prompt. It assumes conditional independence given the intercept. We integrate with 256 and 512 Gauss–Hermite nodes, require agreement of the likelihood ratios within 0.0001 and apply Holm adjustment across the two endpoint tests. Fits with constant cells, unstable gradients or inconsistent quadrature remain unresolved.

### Probe transfer and recovery

At each block we compute the change in AUROC from the frozen BF16 baseline. We center each answer’s tie-adjusted fraction of correctly ranked pairs at its build’s AUROC, divide by its class size and sum contributions by prompt. We subtract BF16 contributions before calculating uncertainty. In each of 10,000 draws one independent standard Gaussian weight per prompt is shared across all contrasts. The 95th percentile of the maximum absolute standardized deviation determines the band width in standard errors. The depth family includes each target and the equal mean at every included block and checkpoint. The separate margin family covers four targets × two true classes × checkpoints at the final block. Its bands apply to mean score shifts. The adjacent threshold changes are in percentage points.

For final-block recovery we use matched bootstrap draws across all checkpoints and readouts. We average the four build contrasts within each draw. Transfer, gain and residual estimates share a family across all included checkpoints, targets and the equal mean. Frozen-transfer differences between checkpoint pairs form a separate family. We split the gain descriptively into scaled minus frozen and refit minus scaled. The optional training subset ranges describe five overlapping samples. They do not provide five independent replicates.

### Reading the intervals

When reading a recovery CSV, use `band_low` and `band_high` to reproduce the simultaneous 95% bands in the Markdown summary. The `low` and `high` columns give the pointwise 95% percentile limits for a single contrast. For synchronized bootstrap families, `band_low` and `band_high` use the 95th percentile of the largest absolute deviation from the observed estimate divided by its bootstrap standard error. Draws lacking either class are dropped together. A constant contrast has no standardized band. Missing limits appear as null. Seed 42 is the default throughout. Each family covers only the comparisons supplied to that analysis. The guarantee does not extend across families.
