# Changelog

## 0.3.0 · BitsBehave (unreleased)

- Consolidated the Python API in `behavior_eval` and the command line in `bitsbehave`. Removed the old command aliases, protocol selector and duplicate collection workflows.
- Added strict IFEval, local scoring callbacks, offline imports, per-requirement regressions and recoveries, endpoint-specific audits and aggregate exports.
- Added named binary probe classes and suite-aware treatment reports. Runs use manifest format three. Local probe data uses a Boolean `label` with explicit class names.
- Replaced preliminary study tables and figures with synthetic examples and workflow guides. We withdrew the previous summary because it reported two simultaneous confidence bands incorrectly. The underlying calculations are unchanged.
- Added equal-weight treatment effects, omnibus refusal tests, simultaneous probe bands and final-block recovery summaries to five-build research reports.
- Added offline `treatment-report` comparisons across checkpoints, with optional SciPy log-odds sensitivity tests, aggregate CSV tables and SVG figures. Current records and cached scores can be replayed offline.

## 0.2.0 · Research preview

- Added an opt-in research protocol with pinned Qwen2.5-Instruct presets and pre-quantized GPTQ comparisons.
- Added matched switch estimates, coverage audits, probe adaptation, prompt bootstrap intervals and optional controls.
- Added resumable version-two runs, numeric score caches, offline analysis and synthetic examples.
- Preserved default legacy commands, existing Runner methods, version-one behavioral records and unversioned legacy probe runs. Research runs require new directories.
- Limited scikit-learn to versions supporting the specified liblinear solver.

## 0.1.0

- Initial paired evaluation, inference runner and activation extraction workflows.
