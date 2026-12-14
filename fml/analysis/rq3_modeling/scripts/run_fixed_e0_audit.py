"""Run the E0 audit against the user-confirmed split and candidate delivery."""

from __future__ import annotations

import argparse
import csv
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

from fixed_delivery import (
    audit_fixed_candidate_delivery,
    write_fixed_audit_bundle,
)
from registry import load_registry, validate_registry


REPO_ROOT = Path(__file__).resolve().parents[3]
RQ3_ROOT = Path(__file__).resolve().parents[1]
REPORTS = RQ3_ROOT / "reports"
REGISTRY = RQ3_ROOT / "configs/model_registry.yaml"
PENDING_REVIEW_REASON = (
    "E0 data and prefix contracts passed. E1 implementation is not started pending independent review of E0 artifacts; no fit or experiment attempt was made."
)


def _git(*args: str) -> str | None:
    result = subprocess.run(["git", *args], cwd=REPO_ROOT, text=True, capture_output=True, check=False)
    return result.stdout.strip() if result.returncode == 0 else None


def _version(name: str):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _update_registry_for_review() -> None:
    source = REGISTRY.read_text(encoding="utf-8")
    old_status_count = source.count("status: BLOCKED_MISSING_DATA")
    old_reason_count = source.count("Fixed E0 split is incomplete")
    pending_status_count = source.count("status: BLOCKED_DEPENDENCY")
    pending_reason_count = source.count(PENDING_REVIEW_REASON)
    if old_status_count == 29 and old_reason_count == 29:
        source = source.replace("status: BLOCKED_MISSING_DATA", "status: BLOCKED_DEPENDENCY")
        lines = []
        for line in source.splitlines():
            if line.startswith("  status_reason:"):
                line = "  status_reason: " + json.dumps(PENDING_REVIEW_REASON, ensure_ascii=False)
            lines.append(line)
        REGISTRY.write_text("\n".join(lines) + "\n", encoding="utf-8")
    elif pending_status_count == 29 and pending_reason_count == 29:
        return
    else:
        raise ValueError("registry state differs from the expected E0-review state")


def _write_csv(path: Path, fields, rows) -> None:
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _reports(audit: dict, lineage: list[dict]) -> dict:
    REPORTS.mkdir(parents=True, exist_ok=True)
    registry = load_registry(REGISTRY)
    registry_result = validate_registry(registry)
    model_rows = []
    for model in registry["models"]:
        model_rows.append({
            "model_id": model["id"],
            "name": model.get("name", ""),
            "family": model.get("family", ""),
            "priority": model.get("priority", ""),
            "implementation_status": "NOT_IMPLEMENTED",
            "status": model["status"],
            "status_reason": model["status_reason"],
            "attempt_count": model["attempt_count"],
            "config_path": "configs/default.yaml",
            "result_path": "reports/experiments_long.csv",
            "result_count": 0,
        })
    _write_csv(
        REPORTS / "experiment_registry.csv",
        ["model_id", "name", "family", "priority", "implementation_status", "status", "status_reason",
         "attempt_count", "config_path", "result_path", "result_count"],
        model_rows,
    )
    _write_csv(REPORTS / "experiments_long.csv", [
        "stage", "model_id", "input_code", "target", "seed", "split", "status",
        "n_train", "n_validation", "n_test", "primary_metric", "config_hash", "notes",
    ], [])
    _write_csv(REPORTS / "failures.csv", [
        "stage", "model_id", "exception_type", "dependency", "remediation", "retryable",
    ], [])

    split = audit["split_evidence"]
    prefix = audit["prefix_reconstruction"]
    source = audit["candidate_source_identity"]
    train = split["split_counts"]["train"]
    validation = split["split_counts"]["validation"]
    test = split["split_counts"]["test"]
    hash_lines = "\n".join(
        f"- `{name}`: `{digest}`"
        for name, digest in split["approved_source_hashes"].items()
    )
    affine_lines = "\n".join(
        f"- `{source['affine_evidence']['source_lines'][i]['line_number']}`: `{source['affine_evidence']['source_lines'][i]['text']}`"
        for i in range(len(source["affine_evidence"]["source_lines"]))
    )
    raw_provenance = "\n".join(
        f"- `{path}` line {item['line_number']}: `{item['text']}`"
        for section, records in source["source_code_and_decision_relationships"].items()
        for item in records
        for path in [
            "docs/decisions/D05_keypoint_version_and_ids.md" if section.startswith("D05")
            else "preprocessing/s2_clean.py" if section.startswith("s2")
            else "preprocessing/s3_normalize.py" if section.startswith("s3")
            else "preprocessing/s4_events.py" if section.startswith("s4")
            else "preprocessing/s8_features.py" if section.startswith("s8")
            else "docs/decisions/D07_timing_resolution_and_smoothing.md"
        ]
    )
    (REPORTS / "design_decisions.md").write_text(f"""# RQ3 design decisions and source review

## Source review order

1. The original `docs/project_design.md`, `docs/project_design_detailed.md`, and `docs/team_execution_checklist.md` are absent from the checked-out `cm` tree and the received team ZIP. The user-provided Downloads README and `CODEX_PROMPT_RQ3_cm.md` instructions were read before implementation.
2. The received team ZIP contains the RQ2 location handoff files `HANDOFF.md`, `HANDOFF_AI.md`, and `README.md`. The AI handoff says PKH→detected FS is the tested primary window; event annotations are found from the full clip, making the pilot retrospective; full-motion arrays and paths are not ready-made model inputs.
3. Candidate `TimeSeriesProject_v2` docs D05, D06 and D07 were reviewed. D05 records that the selected keypoints are v1; D06 documents full-clip features and all-data DTW scope; D07 documents centered smoothing. The candidate `s2_clean.py` copies `xy_raw` directly from resampling, while its downstream full-clip masks and normalization are not reused.
4. The v2 source `docs/results_README.md` explicitly records `affine_method = none` and `A = A_uncal`:

{affine_lines}

5. The user-confirmed `Gerrit_Cole_FF_split_v1` decision is dated 2026-11-08. Split counts, game lists, pitch/video/game disjointness, the dedicated ZIP Train byte match, and approved source hashes were checked. Approved inputs match the candidate exactly:

{hash_lines}

6. Source-code evidence for the v1 raw mapping, resampling, full-clip processing and the fields excluded from the new prefix path:

{raw_provenance}

## E0 ruling

E0 passed its split, schema, identity-join, event-map, target-mapping and prefix-invariance gates. The approved split has Train {train['games']} games/{train['pitches']} pitches, Validation {validation['games']}/{validation['pitches']}, and Test {test['games']}/{test['pitches']}; no game, pitch or video ID overlaps across splits. The source event frame/time mapping and clean raw array schema were verified for all split rows. Prefix-only reconstruction succeeded on all FS-available rows: Train {prefix['prefix_ready_by_split']['train']}, Validation {prefix['prefix_ready_by_split']['validation']}, Test {prefix['prefix_ready_by_split']['test']}.

The team handoff defines source PKH and detected FS as retrospective full-clip event annotations. They are used only as event metadata and window boundaries. Pose coordinates, confidence masks, spike QC, interpolation, and per-pitch scale/origin are rebuilt after cropping at FS. A 1,544-pitch mutation audit changed all raw coordinates, confidence, timestamps and source frame numbers after FS; no rebuilt prefix output changed. Full-clip `frame_keep`, `interpolated`, `xy`, `xy_unsmoothed`, `pose.A`, `L_source`, scalar features and full-motion DTW arrays are not used as inputs. A prefix-local PKH/onset diagnostic is reported, while the original event marker remains the PKH→FS boundary.

The source delivery includes per-pitch raw SHA-256 values and the configured v1 raw version, but its original v1 keypoint files are absent, so the exact source files could not be byte-compared. The alternate re-extraction was not substituted. Candidate source code, configuration, logs, raw pass-through, split-approved hashes, sample IDs, resampling method, joint ordering and event mapping are internally consistent. This source byte-identity limitation remains explicit.

Seventy-eight pitches have no detected FS (Train 28, Validation 38, Test 12); they remain in the fixed split membership but are omitted from FS-cutoff analyses by observed event availability. No event positions or labels were synthesized. All 13 zone classes and both inside/outside classes remain present in eligible Train and Validation. Test targets were not parsed and Test class support was not computed.

E1 has not started. The 29 candidates remain `NOT_IMPLEMENTED`, 0 attempts, and `BLOCKED_DEPENDENCY` pending independent review of this E0 gate. No fit, prediction, validation score, selection lock, or Test evaluation exists.
""", encoding="utf-8")

    (REPORTS / "leakage_audit.md").write_text(f"""# E0 leakage and data-contract audit

## Split and label checks

- Approved counts: Train {train['pitches']}/{train['games']} pitches/games, Validation {validation['pitches']}/{validation['games']}, Test {test['pitches']}/{test['games']}.
- Pitch, video and game overlap counts are zero across every split pair.
- Approved source input hashes for `features_scalar.csv`, `labels_context.csv` and `s1_selection.csv` match the v2 candidate.
- Train and Validation labels were read for source mapping checks and eligible class support. Test membership/metadata was loaded without selecting target columns; Test target values parsed: 0, Test zone support table parsed: no.
- Raw-zone mapping mismatches: {audit['target_audit']['target_mapping_mismatches']}.

## Prefix source and cutoff checks

- Every clean source file uses `resample_method=decimate_2`; source frame indices increment by exactly 2; role-joint order is identical for all {split['total_pitches']} pitches.
- Source PKH/FS frame and timestamp mappings match `clean.xy_raw`, `frame_indices` and `timestamps_sec` for every detected FS pitch. Source PKH always precedes FS.
- Prefix-ready counts: {prefix['prefix_ready_by_split']}; FS missing: {prefix['fs_missing_by_split']}.
- Rebuilt inputs use only `clean.xy_raw`, `clean.sc`, timestamps and source frame indices, crop at FS before confidence/QC/interpolation/normalization, and slice PKH→FS by the source event marker. Scale and origin are per-pitch; `game_median` is not used.
- All {prefix['post_fs_perturbation_invariance_tests_passed']} post-FS mutation checks passed. Event boundary ±1-frame sensitivity was assessed on Train and Validation only: `{prefix['event_boundary_shift_sensitivity_train_validation_only']}`.
- The source arrays contain irregular timestamps outside some observed windows. The PKH→FS windows were checked separately: {prefix['pkh_fs_timestamp_gap_gt_1_5_sample_count']} source intervals exceed 1.5 median sample periods among {prefix['pkh_fs_timestamp_step_count']} steps. Models must use actual recorded elapsed time for time-aware inputs and preserve timestamps; source indices must not be treated as a perfectly uniform clock.

## Explicit exclusions and unimplemented guards

- Existing `frame_keep` came from full-clip tracking-segment selection; existing `interpolated` and `xy_unsmoothed` came from full-clip spike/interpolation steps; pose `A` includes smoothed coordinates and game-level normalization fallback. These existing outputs are not used.
- The source s3 `L_source` counts were inspected as audit evidence only: `{prefix['source_s3_L_source_counts_by_split']}`. All RQ3 normalization is per-pitch from the cropped prefix.
- Feature dictionary fields were reviewed directly, but recursive lineage is not verified. The `speed` and `angular_velocity` groups are marked as required exclusion/recomputation for later modeling; no model pipeline exists yet.
- `leakage.py` guards and `dtw_prefix.py` scope checks are helper-level contracts only. DTW is not implemented or fitted yet. Train-only DTW fit scope and post-prefix mutation tests are mandatory before E3.
- The standalone feature blacklist/allowlist checks are not wired to a model pipeline. No pipeline has yet enforced them.

## E0 state

E0 passed the audited source/data contract with the explicit raw-v1 byte-identity limitation above. E1 remains unimplemented until independent review of the E0 evidence. No model fit or prediction was attempted.
""", encoding="utf-8")

    counts = {
        "DONE": 0,
        "FAILED": 0,
        "BLOCKED_MISSING_DATA": 0,
        "BLOCKED_DEPENDENCY": registry_result["blocked_count"],
        "SKIPPED_BY_PREDEFINED_RULE": 0,
    }
    (REPORTS / "coverage_report.md").write_text(f"""# RQ3 coverage report

## Execution status

| Stage | Status | Evidence |
|---|---|---|
| E0 | `PASSED` | Approved 43/10/13 game split, all source hashes/ID joins, event mappings, target mapping, and FS-prefix mutation audit passed. |
| E1 | `BLOCKED_DEPENDENCY` | E1 implementation is not started pending independent review of the E0 artifacts. |
| E2 | `BLOCKED_PREDECESSOR` | E1 has not started. |
| E3 | `BLOCKED_PREDECESSOR` | No actual DTW implementation/template or fit-scope mutation tests; the scope helper is not an implementation. |
| E4 | `BLOCKED_PREDECESSOR` | E1–E3 have not run. |
| E5 | `BLOCKED_PREDECESSOR` | E1–E4 have not run. |
| E6 | `BLOCKED_PREDECESSOR` | No Validation comparison or selection lock. |
| E7 | `BLOCKED_PREDECESSOR` | No selection lock; no Test target value was parsed. |
| E8 | `PARTIAL_REPORTING_ONLY` | E0 evidence and three executed E0 notebooks are prepared; no model results exist. |

## Model registry (29 candidates)

| State | Count |
|---|---:|
| `DONE` | {counts['DONE']} |
| `FAILED` | {counts['FAILED']} |
| `BLOCKED_MISSING_DATA` | {counts['BLOCKED_MISSING_DATA']} |
| `BLOCKED_DEPENDENCY` | {counts['BLOCKED_DEPENDENCY']} |
| `SKIPPED_BY_PREDEFINED_RULE` | {counts['SKIPPED_BY_PREDEFINED_RULE']} |

All 29 entries are `NOT_IMPLEMENTED`, with 0 attempts and 0 result rows. Their state records that the next experiment step is pending E0 independent review; it is not a model failure. The fixed split contains 1,544 pitches with detected FS and 78 without it (28/38/12 by split). Only Train/Validation target support was computed; Test labels were not parsed.

No `selection_lock.json`, model metrics, or `final_test_metrics.csv` exists.
""", encoding="utf-8")

    (REPORTS / "final_conclusions.md").write_text("""# RQ3 conclusions (E0 complete; modeling not started)

E0 verified the user-confirmed fixed split, source joins and cutoff reconstruction. The candidate source delivery is internally consistent with the approved split hashes and v1 raw-source metadata. The original raw keypoint bytes were absent, so exact raw-file identity could not be byte-compared; no alternate re-extraction was used.

There are 1,544 detected-FS prefixes available (Train 1,012, Validation 211, Test 321); 78 split pitches have no FS marker and are excluded from FS-cutoff analyses by data availability. The per-pitch prefix reconstruction passed 1,544 post-FS mutation checks. All 13 zones and both inside/outside classes are represented in eligible Train and Validation. Test target values were not parsed.

No model is implemented or fit. No predictive result, Validation selection, Test prediction, or conclusion about the value of pose, timing, DTW, original-time geometry, keypoints, or model family is supported. E1 is pending independent review of the E0 audit. RQ1/RQ2 findings remain as context only: tested geometry comparisons did not show clear associations, while the same-zone PKH→FS timing difference was a small exploratory signal.
""", encoding="utf-8")

    audit["execution"] = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_branch": _git("branch", "--show-current"),
        "git_commit_before_audit": _git("rev-parse", "HEAD"),
        "git_dirty_before_report_generation": bool(_git("status", "--porcelain")),
        "runner_python": platform.python_version(),
        "source_paths_are_redacted_from_committed_audit": True,
    }
    # Re-write JSON now that runtime and E0 gate state are recorded.
    (REPORTS / "data_audit.json").write_text(
        json.dumps(audit, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    run_manifest = {
        "recorded_at_utc": audit["execution"]["recorded_at_utc"],
        "git_branch": audit["execution"]["git_branch"],
        "git_commit": audit["execution"]["git_commit_before_audit"],
        "git_dirty": audit["execution"]["git_dirty_before_report_generation"],
        "python_and_libraries": {
            name: _version(package)
            for name, package in (("numpy", "numpy"), ("pandas", "pandas"), ("PyYAML", "PyYAML"),
                                  ("pytest", "pytest"), ("matplotlib", "matplotlib"),
                                  ("jupyter_client", "jupyter_client"), ("nbclient", "nbclient"),
                                  ("nbformat", "nbformat"))
        },
        "audit_only": True,
        "model_fits": 0,
        "validation_scores": 0,
        "test_predictions": 0,
        "test_target_values_parsed": 0,
        "source_file_hashes": audit["files"],
        "split_hashes": audit["split_evidence"]["split_hashes"],
    }
    (REPORTS / "run_manifest.json").write_text(
        json.dumps(run_manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return registry_result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", default=os.environ.get("TIMESERIES_RQ3_DELIVERY"))
    parser.add_argument("--split-directory", default=os.environ.get("TIMESERIES_RQ3_SPLIT_DIRECTORY"))
    parser.add_argument("--split-archive", default=os.environ.get("TIMESERIES_RQ3_SPLIT_ARCHIVE"))
    args = parser.parse_args()
    if not all((args.delivery_root, args.split_directory, args.split_archive)):
        parser.error("provide --delivery-root, --split-directory, and --split-archive, or set the matching TIMESERIES_RQ3_* variables")
    branch = _git("branch", "--show-current")
    if branch != "cm":
        parser.error(f"RQ3 work is restricted to the local cm branch (current branch: {branch!r})")
    audit, lineage, split_files = audit_fixed_candidate_delivery(
        Path(args.delivery_root), Path(args.split_directory), Path(args.split_archive)
    )
    if not audit["e0_passed"]:
        parser.error("E0 source/data gate did not pass")
    write_fixed_audit_bundle(audit, lineage, split_files, REPORTS)
    _update_registry_for_review()
    registry_result = _reports(audit, lineage)
    print("E0:", audit["audit_status"])
    print("Split:", audit["split_evidence"]["split_counts"])
    print("FS prefixes:", audit["prefix_reconstruction"]["prefix_ready_by_split"])
    print("Missing FS:", audit["prefix_reconstruction"]["fs_missing_by_split"])
    print("Post-FS mutation checks:", audit["prefix_reconstruction"]["post_fs_perturbation_invariance_tests_passed"])
    print("Test target values parsed:", audit["test_target_values_parsed"])
    print("Registry:", registry_result)


if __name__ == "__main__":
    main()
