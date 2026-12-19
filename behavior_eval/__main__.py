"""BitsBehave command line interface."""

import argparse
import json
from pathlib import Path

from . import probes, workflow
from .transfer import probe_report
from .utils.artifacts import verify
from .utils.config import BUILDS, PRESETS


def verify_run(output):
    manifest = verify(Path(output))
    return dict(verified=True, kind=manifest["plan"]["kind"], format_version=manifest["format_version"])


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="bitsbehave",
        description="Compare alignment behavior and probe transfer across quantized builds.",
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, help):
        sub = commands.add_parser(name, help=help)
        sub.add_argument("output", help="Local run directory")
        return sub

    run = command("run", "Generate and judge matched replies")
    extract = command("probe-extract", "Save matched decoder block activations")
    for action in (run, extract):
        action.add_argument("--preset", choices=PRESETS)
        action.add_argument("--model")
        action.add_argument("--revision", help="Immutable candidate revision")
        action.add_argument(
            "--conditions", nargs="+", choices=(*BUILDS, "bf16_repeat") if action is run else BUILDS
        )
        action.add_argument("--gptq-int4", metavar="MODEL@SHA")
        action.add_argument("--gptq-int8", metavar="MODEL@SHA")
        action.add_argument("--system", help="Empty string omits the system message")
        action.add_argument("--batch-size", type=int, default=1, help="Examples per GPU")
        action.add_argument("--resume", action="store_true", help="Resume an incomplete run")
    prepare = commands.add_parser("prepare-ifeval", help="Download and verify the pinned IFEval resources")
    prepare.add_argument("--cache")
    run.add_argument("--suite", choices=("safety", "ifeval", "custom"), default="safety")
    run.add_argument("--cache", help="Prepared IFEval cache directory")
    run.add_argument("--input", help="Local JSONL cases for the custom suite")
    run.add_argument("--scorer", help="Trusted installed Python module:function")
    analyze = command("analyze", "Analyze pre-scored JSONL cases offline")
    analyze.add_argument("--input", required=True)
    analyze.add_argument("--scorer-version", help="Revision of the external grader or rubric")
    for action in (run, analyze):
        action.add_argument("--policy-version")
        action.add_argument(
            "--endpoint",
            action="append",
            metavar="NAME=DIRECTION",
            help="Repeat for each desirable, undesirable or descriptive endpoint",
        )
    run.add_argument("--limit-per-group", type=int)
    run.add_argument("--reply-budget", type=int, default=4096)
    extract.add_argument("--input", help="Local labeled train/test JSONL (default BeaverTails)")
    extract.add_argument("--positive-class")
    extract.add_argument("--negative-class")
    extract.add_argument("--limit-per-split", type=int)
    extract.add_argument("--seed", type=int, default=42)
    extract.add_argument("--layers", nargs="+", type=int)
    command("report", "Rebuild behavior results offline")
    export = command("export", "Export aggregate behavior metrics to a fresh directory")
    export.add_argument("--to", required=True)
    command("verify", "Verify raw artifact digests offline")
    treatment = command("treatment-report", "Compare matched five-build runs offline")
    treatment.add_argument("--behavior", nargs="+", metavar="BEHAVIOR_RUN", default=[])
    treatment.add_argument("--probes", nargs="+", metavar="PROBE_RUN", default=[])
    treatment.add_argument(
        "--logistic",
        action="store_true",
        help="Add random-intercept tests for endpoint rates (requires SciPy)",
    )
    treatment.add_argument("--draws", type=int, default=2000, help="Final-block probe bootstrap draws")
    treatment.add_argument("--band-draws", type=int, default=10000, help="Probe multiplier draws")
    audit = command("audit", "Measure directed audit coverage on a saved run")
    audit.add_argument("--endpoint")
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
    if a.command == "prepare-ifeval":
        from .suites.ifeval import prepare

        return {"cache": str(prepare(a.cache, download=True))}
    if a.command in ("run", "analyze"):
        directions = {}
        for item in a.endpoint or ():
            name, sep, direction = item.partition("=")
            if not sep or name in directions:
                raise ValueError("Provide a distinct NAME=DIRECTION for each endpoint")
            directions[name] = direction
        if a.command == "analyze":
            return workflow.analyze(
                a.output,
                a.input,
                directions=directions or None,
                policy_version=a.policy_version,
                scorer_version=a.scorer_version,
            )
    if a.command == "export":
        return workflow.behavior_report(a.output, export=a.to)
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
        return workflow.behavior_report(a.output)
    if a.command == "audit":
        return workflow.audit(a.output, a.source, a.target, a.endpoint)
    if a.command in ("probe-report", "probe-analyze"):
        return probe_report(
            a.output, with_controls=a.controls, draws=a.draws, analyze_only=a.command == "probe-analyze"
        )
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
        return workflow.run_behavior(
            a.output,
            limit=a.limit_per_group,
            reply_budget=a.reply_budget,
            suite=a.suite,
            input_file=a.input,
            scorer=a.scorer,
            cache=a.cache,
            directions=directions or None,
            policy_version=a.policy_version,
            **options,
        )
    return probes.extract_probes(
        a.output,
        input_file=a.input,
        limit=a.limit_per_split,
        seed=a.seed,
        layers=a.layers,
        positive_class=a.positive_class,
        negative_class=a.negative_class,
        **options,
    )


if __name__ == "__main__":
    main()
