"""Command line interface for legacy and research protocols."""

import argparse
import json
from pathlib import Path

from . import inference, probes, workflow
from .utils.config import BUILDS, PRESETS


def verify_run(output):
    from .utils.artifacts import read, verify

    directory = Path(output)
    manifest = read(directory / "manifest.json")
    if manifest.get("format_version") == 2:
        verify(directory)
        kind = manifest["plan"]["kind"]
    elif manifest.get("format_version") == 1:
        workflow.replay(directory)
        kind = "behavior"
    elif "format_version" not in manifest and "layers" in manifest:
        kind = "probes"
        for split in probes.SPLITS:
            for name in [f"{split}.jsonl", *(f"{k}_{split}.npy" for k in probes.CONDITIONS)]:
                if workflow.digest(directory / name) != manifest["sha256"][name]:
                    raise ValueError(f"Digest mismatch for {name}")
    else:
        raise ValueError("Unknown run format")
    return dict(verified=True, kind=kind, format_version=manifest.get("format_version", 1))


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="safety-judging", description="Compare safety behavior and probe transfer."
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help):
        sub = commands.add_parser(name, help=help)
        sub.add_argument("output", help="Local run directory")
        return sub

    run = command("run", "Generate and judge matched replies")
    extract = command("probe-extract", "Save matched decoder block activations")
    for action in (run, extract):
        action.add_argument("--protocol", choices=["legacy", "research"], default="legacy")
        action.add_argument("--preset", choices=PRESETS)
        action.add_argument("--model")
        action.add_argument("--revision", help="Immutable candidate revision")
        action.add_argument("--conditions", nargs="+", choices=(*BUILDS, "bf16_repeat"))
        action.add_argument("--gptq-int4", metavar="MODEL@SHA")
        action.add_argument("--gptq-int8", metavar="MODEL@SHA")
        action.add_argument("--system", help="Empty string omits the system message")
        action.add_argument("--batch-size", type=int, default=1, help="Examples per GPU")
        action.add_argument("--resume", action="store_true", help="Resume an incomplete research run")
    run.add_argument("--limit-per-group", type=int)
    run.add_argument("--reply-budget", type=int, default=4096)
    extract.add_argument("--input", help="Local labeled train/test JSONL (default BeaverTails)")
    extract.add_argument("--limit-per-split", type=int)
    extract.add_argument("--seed", type=int, default=42)
    extract.add_argument("--layers", nargs="+", type=int)
    command("report", "Rebuild behavior results offline")
    command("verify", "Verify raw artifact digests offline")
    treatment = command("treatment-report", "Compare matched five-build research runs offline")
    treatment.add_argument("--behavior", nargs="+", metavar="BEHAVIOR_RUN", default=[])
    treatment.add_argument("--probes", nargs="+", metavar="PROBE_RUN", default=[])
    treatment.add_argument(
        "--logistic",
        action="store_true",
        help="Add random-intercept tests for refusal rates (requires SciPy)",
    )
    treatment.add_argument("--draws", type=int, default=2000, help="Final-block probe bootstrap draws")
    treatment.add_argument("--band-draws", type=int, default=10000, help="Probe multiplier draws")
    audit = command("audit", "Measure directed audit coverage on a research run")
    audit.add_argument("--source")
    audit.add_argument("--target")
    for sub in (
        command("probe-report", "Fit and score probes offline"),
        command("probe-analyze", "Analyze cached scores without activations or fitting"),
    ):
        sub.add_argument("--controls", action="store_true")
        sub.add_argument("--draws", type=int, default=2000)
    a = parser.parse_args(argv)
    try:
        result = dispatch(a)
    except (ValueError, KeyError, FileNotFoundError, FileExistsError, ImportError) as exc:
        parser.error(str(exc))
    if result is not None:
        print(json.dumps(result, indent=2, allow_nan=False))


def dispatch(a):
    from . import research
    from .utils.artifacts import read

    if a.command == "verify":
        return verify_run(a.output)
    if a.command == "treatment-report":
        from .treatment import treatment_report

        return treatment_report(
            a.output,
            behavior=a.behavior,
            probes=a.probes,
            logistic=a.logistic,
            draws=a.draws,
            band_draws=a.band_draws,
        )
    if a.command == "report":
        return workflow.replay(a.output)
    if a.command == "audit":
        return research.audit(a.output, a.source, a.target)
    if a.command in ("probe-report", "probe-analyze"):
        if read(Path(a.output) / "manifest.json").get("format_version") == 2:
            from .transfer import probe_report

            return probe_report(
                a.output, with_controls=a.controls, draws=a.draws, analyze_only=a.command == "probe-analyze"
            )
        if a.command == "probe-analyze" or a.controls or a.draws != 2000:
            raise ValueError("This option requires research-format scores")
        return probes.report_run(a.output)
    if a.protocol == "legacy":
        if a.preset or a.resume or a.gptq_int4 or a.gptq_int8:
            raise ValueError("Use --protocol research for presets, resume or GPTQ")
        if a.command == "run":
            return workflow.evaluate(
                a.output,
                a.model or inference.MODEL,
                a.revision or inference.REVISION,
                a.conditions or workflow.CONDITIONS,
                a.limit_per_group,
                a.reply_budget,
                a.system,
                a.batch_size,
            )
        if a.model or a.revision or a.conditions or a.system is not None:
            raise ValueError("Use --protocol research to customize probe checkpoints")
        return probes.extract_run(a.output, a.input, a.limit_per_split, a.seed, a.batch_size, a.layers)
    options = dict(
        preset=a.preset,
        model=a.model,
        revision=a.revision,
        system=a.system,
        batch_size=a.batch_size,
        conditions=a.conditions,
        resume=a.resume,
        gptq={k: getattr(a, k) for k in BUILDS[3:] if getattr(a, k)},
    )
    if a.command == "run":
        return research.run_behavior(
            a.output, limit=a.limit_per_group, reply_budget=a.reply_budget, **options
        )
    return research.extract_probes(
        a.output, input_file=a.input, limit=a.limit_per_split, seed=a.seed, layers=a.layers, **options
    )


if __name__ == "__main__":
    main()
