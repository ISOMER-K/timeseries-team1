"""Command line for split validation, offline smoke checks, and RQ3 runs."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .data import load_linked_dataset
from .pipeline import (
    assert_config_ready,
    assert_locked_split,
    assert_test_evaluation_allowed,
    load_config,
    paths_from_config,
    run_development_smoke,
    run_experiment,
    validate_split_manifest,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="rq3-modeling", description="Leakage-aware RQ3 modeling pipeline")
    subparsers = parser.add_subparsers(dest="command", required=True)
    validate = subparsers.add_parser("validate", help="validate fixed split and linked local data inputs")
    validate.add_argument("--config", required=True)
    smoke = subparsers.add_parser("smoke", help="run a labeled synthetic development smoke check")
    smoke.add_argument("--output", help="optional JSON summary path")
    run = subparsers.add_parser("run", help="train on train and evaluate validation (test is gated)")
    run.add_argument("--config", required=True)
    run.add_argument("--family", required=True, choices=["frequency_prior", "context_only", "S", "U", "T", "Q"])
    run.add_argument("--model", required=True, choices=["frequency_prior", "logistic", "lightgbm", "gru"])
    run.add_argument("--output-root", default="modeling/rq3/runs")
    run.add_argument("--evaluation-split", default="validation", choices=["validation", "test"])
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    if args.command == "smoke":
        summary = run_development_smoke()
        if args.output:
            output = Path(args.output).expanduser().resolve()
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    config = load_config(args.config)
    if args.command == "validate":
        paths = paths_from_config(config)
        summary = validate_split_manifest(paths.manifest_csv)
        assert_locked_split(summary)
        linked = load_linked_dataset(paths)
        result = {
            "run_type": "data_validation_only",
            "split": summary,
            "linked_pitch_rows": int(len(linked.frame)),
            "sequence_records": int(len(linked.sequences.video_ids)),
            "linked_unique_video_ids": int(linked.frame["video_id"].nunique()),
            "research_training_run": False,
            "test_evaluated": False,
        }
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0

    assert_config_ready(config, family=args.family, model=args.model)
    if args.evaluation_split == "test":
        assert_test_evaluation_allowed(config)
    paths = paths_from_config(config)
    linked = load_linked_dataset(paths)
    output = run_experiment(
        config,
        linked,
        family=args.family,
        model_name=args.model,
        output_root=args.output_root,
        evaluation_split=args.evaluation_split,
    )
    print(json.dumps({"run_type": "research_candidate", "output_dir": str(output), "evaluation_split": args.evaluation_split}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2)

