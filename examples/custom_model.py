"""Validate a custom configuration offline. Pass --run to download and judge on CUDA."""

import argparse
import json

from safety_judging.research import run_behavior
from safety_judging.utils.config import configure


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("--system", default="")
    parser.add_argument("--run", metavar="NEW_DIRECTORY")
    args = parser.parse_args()
    options = dict(model=args.model, revision=args.revision, system=args.system, conditions=["bf16", "nf4"])
    if args.run:
        result = run_behavior(args.run, limit=2, **options)
    else:
        result = configure("behavior", **options)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
