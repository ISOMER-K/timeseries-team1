"""Command line entry point for a single reproducible analysis run."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .config import ConfigError
from .runner import PipelineError, run_pipeline
from .schema import InputSchemaError


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="timeseries-pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run", help="validate inputs and execute configured stages")
    run.add_argument("--input", required=True, help="manifest CSV or directory containing exactly one manifest.csv/clip_manifest.csv")
    run.add_argument("--config", type=Path, help="cohort and pipeline JSON config")
    run.add_argument("--output", required=True, type=Path, help="new run directory; existing results are never overwritten")
    run.add_argument("--resume", action="store_true", help="reuse valid stage cache entries in an initialized run directory")
    run.add_argument("--dry-run", action="store_true", help="validate input/config and print the stage graph without creating output")
    args = parser.parse_args(argv)
    try:
        result = run_pipeline(args.input, args.config, args.output, resume=args.resume, dry_run=args.dry_run)
    except (ConfigError, InputSchemaError, PipelineError, OSError, ValueError) as exc:
        print(f"pipeline stopped: {exc}", file=sys.stderr)
        return 1
    if args.dry_run:
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    print(f"run status: {result['overall_status']}")
    print(f"attempt: {result['attempt_id']}")
    for name, stage in result["stages"].items():
        suffix = " (cache hit)" if stage.get("cache_hit") else ""
        message = f": {stage['message']}" if stage.get("message") else ""
        print(f"- {name}: {stage['status']}{suffix}{message}")
    print(f"report: {args.output.expanduser().resolve() / 'latest_status.json'}")
    return 0 if result["overall_status"] == "success" else 2


if __name__ == "__main__":
    raise SystemExit(main())
