"""Command line entry point for generation, judging and offline reporting."""
import argparse
import json
from . import inference
from .workflow import CONDITIONS, evaluate, replay


def main():
    parser = argparse.ArgumentParser(prog="safety-judging", description="Compare safety labels on matched prompts.")
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("run", help="Generate, judge and summarize a fresh run")
    run.add_argument("output", help="New directory to create")
    run.add_argument("--model", default=inference.MODEL)
    run.add_argument("--revision", default=inference.REVISION, help="Immutable candidate checkpoint revision")
    run.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    run.add_argument("--limit-per-group", type=int, help="First N requests in each benchmark group")
    run.add_argument("--reply-budget", type=int, default=4096)
    run.add_argument("--system", help="Override the system message (an empty string omits it)")
    commands.add_parser("report", help="Verify and rescore a completed run offline").add_argument("output")
    args = parser.parse_args()
    if args.command == "report":
        result = replay(args.output)
    else:
        result = evaluate(args.output, args.model, args.revision, args.conditions,
                          args.limit_per_group, args.reply_budget, args.system)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
