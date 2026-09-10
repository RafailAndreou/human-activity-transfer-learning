"""Continue one interrupted run in a new folder with laptop-friendly pacing."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-run", required=True)
    parser.add_argument("--run-name", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    for name in (args.source_run, args.run_name):
        if not name or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in name):
            parser.error("Run names must contain letters, numbers, underscores or hyphens")
    previous = json.loads((root / "reports" / args.source_run / "provenance.json").read_text())
    settings = previous["arguments"]
    log_path = root / "reports" / f"{args.run_name}.log"
    if log_path.exists() or (root / "checkpoints" / args.run_name).exists():
        parser.error("Destination already exists")
    command = [
        sys.executable, "-B", "-u", str(root / "scripts" / "05_train.py"),
        "--resume", str(root / "checkpoints" / args.source_run / "last.pt"),
        "--run-name", args.run_name, "--seed", str(previous["config"]["seed"]),
        "--strategy", settings["strategy"], "--epochs", str(settings["epochs"]),
        "--device", "cuda", "--batch-delay", "0.15", "--temperature-limit", "75",
        "--workers", "0", "--cpu-threads", "1",
        "--representation", settings.get("representation", "xyz"),
    ]
    if settings["config"]:
        command += ["--config", settings["config"]]
    if settings["no_pretrained"]:
        command += ["--no-pretrained"]
    print(f"Continuing {args.source_run}. Progress is also saved to {log_path}.", flush=True)
    with log_path.open("x", encoding="utf-8") as log:
        with subprocess.Popen(command, cwd=root.parents[1], stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace", env={**os.environ, "PYTHONIOENCODING": "utf-8"}) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            result = process.wait()
    if result:
        raise SystemExit(f"Training stopped with code {result}. See {log_path}.")
    print("Run finished. No additional training will start automatically.", flush=True)


if __name__ == "__main__":
    main()
