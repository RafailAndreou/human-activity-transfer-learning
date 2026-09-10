"""Run the three unfinished XYZ strategy experiments safely and sequentially."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


PLAN = (
    ("xyz_imagenet_head_seed44", 44, "head"),
    ("xyz_imagenet_partial_seed43", 43, "finetune"),
    ("xyz_imagenet_partial_seed44", 44, "finetune"),
)


def command_for(root: Path, name: str, seed: int, strategy: str,
                temperature_limit: int, batch_delay: float) -> list[str]:
    return [
        sys.executable, "-B", "-u", str(root / "scripts" / "05_train.py"),
        "--run-name", name,
        "--strategy", strategy,
        "--epochs", "25",
        "--seed", str(seed),
        "--device", "cuda",
        "--representation", "xyz",
        "--temperature-limit", str(temperature_limit),
        "--batch-delay", str(batch_delay),
        "--workers", "0",
        "--cpu-threads", "1",
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--temperature-limit", type=int, default=75)
    parser.add_argument("--batch-delay", type=float, default=0.15)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if not 50 <= args.temperature_limit <= 85:
        parser.error("--temperature-limit must be between 50 and 85 C")
    if args.batch_delay < 0:
        parser.error("--batch-delay cannot be negative")

    root = Path(__file__).resolve().parents[1]
    for name, _, _ in PLAN:
        targets = (root / "reports" / name, root / "checkpoints" / name,
                   root / "reports" / f"{name}.log")
        if any(path.exists() for path in targets):
            raise FileExistsError(
                f"Refusing to overwrite or skip {name}; inspect its existing artifacts")

    if args.dry_run:
        for item in PLAN:
            print(subprocess.list2cmdline(command_for(
                root, *item, args.temperature_limit, args.batch_delay)))
        return

    for position, (name, seed, strategy) in enumerate(PLAN, 1):
        command = command_for(
            root, name, seed, strategy, args.temperature_limit, args.batch_delay)
        log_path = root / "reports" / f"{name}.log"
        print(f"\n[{position}/{len(PLAN)}] Starting {name}", flush=True)
        print("Progress is visible here and copied to:", log_path, flush=True)
        with log_path.open("x", encoding="utf-8") as log:
            with subprocess.Popen(
                command,
                cwd=root.parents[1],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                env={**os.environ, "PYTHONIOENCODING": "utf-8"},
            ) as process:
                assert process.stdout is not None
                for line in process.stdout:
                    print(line, end="", flush=True)
                    log.write(line)
                    log.flush()
                return_code = process.wait()
        if return_code:
            raise SystemExit(
                f"{name} stopped with code {return_code}. Later runs were not started.")
        print(f"Completed {name}", flush=True)

    print("\nAll three XYZ strategy runs completed. No test evaluation was started.",
          flush=True)


if __name__ == "__main__":
    main()
