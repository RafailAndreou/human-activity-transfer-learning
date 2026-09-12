"""Frozen evaluation; defaults to a dry run without opening test data."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.final_evaluation import RUNS, preflight, evaluate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, choices=RUNS)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config, state, provenance = preflight(args.run)
    if args.execute:
        evaluate(args.run, config, state, provenance)
    else:
        print(f"PASS: {args.run}; protocol/checkpoint/non-test inputs verified.")
        print("No test data opened or outputs created. Test/CUDA checks deferred.")


if __name__ == "__main__":
    main()
