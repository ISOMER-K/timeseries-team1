"""Run the read-only E0 source/split audit and write small RQ3 reports."""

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

from audit_delivery import audit_candidate_delivery, write_audit_bundle
from registry import load_registry, validate_registry


REPO_ROOT = Path(__file__).resolve().parents[3]
RQ3_ROOT = Path(__file__).resolve().parents[1]
REPORTS = RQ3_ROOT / "reports"
REGISTRY_PATH = RQ3_ROOT / "configs/model_registry.yaml"


def _version(distribution_name):
    try:
        return importlib.metadata.version(distribution_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_value(*args):
    result = subprocess.run(
        ["git", *args], cwd=REPO_ROOT, text=True, capture_output=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


def _write_csv(path, fieldnames, rows):
    with path.open("w", newline="", encoding="utf-8") as output:
        writer = csv.DictWriter(
            output, fieldnames=fieldnames, extrasaction="ignore", lineterminator="\n"
        )
        writer.writeheader()
        writer.writerows(rows)


def _write_registry_report():
    registry = load_registry(REGISTRY_PATH)
    result = validate_registry(registry)
    rows = []
    for model in registry["models"]:
        rows.append({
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
        ["model_id", "name", "family", "priority", "implementation_status", "status",
         "status_reason", "attempt_count", "config_path", "result_path", "result_count"],
        rows,
    )
    return result, rows


def _write_empty_ledgers():
    _write_csv(
        REPORTS / "experiments_long.csv",
        ["stage", "model_id", "input_code", "target", "seed", "split", "status",
         "n_train", "n_validation", "n_test", "primary_metric", "config_hash", "notes"],
        [],
    )
    _write_csv(
        REPORTS / "failures.csv",
        ["stage", "model_id", "exception_type", "dependency", "remediation", "retryable"],
        [],
    )


def _write_design_decisions(audit):
    delivery = audit["delivery"]
    evidence = delivery["affine_evidence"]
    evidence_lines = "\n".join(
        f"- `{delivery['run_readme_path']}:{item['line_number']}`: `{item['text']}`"
        for item in evidence["source_lines"]
    ) or "- No matching source lines were found."
    missing = ", ".join(audit["split_evidence"]["missing_required_heldout_manifests"])
    text = f"""# RQ3 design decisions and source review

## Source review order

1. `docs/project_design.md`, `docs/project_design_detailed.md`, and `docs/team_execution_checklist.md` are absent from the checked-out `cm` tree and from the received team ZIP. Their original project-level design cannot be independently reviewed in this checkout.
2. The received ZIP contains `analysis/GerritCole_RQ2_location_followup_20261109/HANDOFF.md`, `HANDOFF_AI.md`, and `README.md`. These set detected FS as the common retrospective cutoff, exclude post-FS values and FS-to-BR* duration, preserve 13-zone and recorded inside/outside as distinct targets, and require train-only DTW templates and independent game splits. The handoff says the split was fixed on 2026-11-08, but this ZIP contains only Train.
3. The ZIP contains RQ1 arrays, figures and CSV tables, including phase variation, method sensitivity and duration comparison. It has no RQ1 README or consolidated QC summary. RQ1 evidence is treated as context only; full-motion arrays and paths are not model inputs.
4. `data/README.md` in this repository identifies `GerritCole_30fps_v1` as an older preprocessed set, not the latest 1,622-pitch feature cohort. That directory was not used for this RQ3 audit.
5. The external candidate `TimeSeriesProject_v2` contains a v2 (2026-11-06) feature dictionary and an `A_uncal` stream. Its source README states non-affine handling as follows:

{evidence_lines}

The archived Train manifest’s 1,040 video IDs, pitch IDs and Train labels all join to this candidate’s pose/features/events. This establishes Train ID consistency, not a signed byte-for-byte identity with the separately named `GerritCole_v2_no_affine` delivery. The source is therefore recorded as a candidate delivery, not an approved replacement.

The source table intersection contains {audit['source_schema']['feature_cohort_2022_2023_ff_ids']} feature-cohort pitches across {audit['source_schema']['feature_cohort_2022_2023_ff_games']} distinct games in the 2022–2023 FF label rows. The game count was computed from `game_pk` after intersecting label video IDs with both pose and framewise-feature IDs.

## Ruling for this run

E0 remains blocked because the validation and test manifests are missing: `{missing}`. No random or reconstructed split is allowed. No model was implemented or attempted, no validation selection was made, and no Test manifest, Test zone support, prediction or score was computed. The full label/context table was read for Train joins and cohort membership counts; non-Train target values were not tabulated or used. The 29 registry rows remain `BLOCKED_MISSING_DATA`, `NOT_IMPLEMENTED`, attempt count 0.

Direct feature-dictionary fields were inspected. The dictionary does not provide a complete recursive dependency graph, so recursive feature lineage is not verified. The existing DTW helper validates only training-ID scope; it does not implement DTW or fit a template.
"""
    (REPORTS / "design_decisions.md").write_text(text, encoding="utf-8")


def _write_leakage_report(audit):
    schema = audit["source_schema"]
    cutoff = schema["train_event_cutoff_mapping"]
    train = audit["split_evidence"]["train"]
    text = f"""# E0 leakage and data-contract audit

## Evidence checked

- Train pitch/game IDs are unique: {train['pitches']} pitches across {train['games']} games.
- Fixed raw zone mapping is consistent for {train['expected_zone_mapping_matches']}/{train['pitches']} Train labels; the label join agrees on pitch, video, game and zone for {train['label_join_consistency_matches']}/{train['pitches']} rows.
- Train IDs join to labels, events, pose and unsmoothed framewise geometry: {schema['train_join_counts']}.
- PKH source frame/time mapping agrees for {cutoff['pkh_frame_match']}/{cutoff['pkh_frame_checked']} frames and {cutoff['pkh_time_within_half_frame']}/{cutoff['pkh_frame_checked']} times within half a source frame.
- Detected FS source frame/time mapping agrees for {cutoff['fs_frame_match']}/{cutoff['fs_frame_checked']} available frames and {cutoff['fs_time_within_half_frame']}/{cutoff['fs_frame_checked']} times within half a source frame. FS is absent on {cutoff['fs_missing']}/{train['pitches']} Train pitches; missing-row `fs_method` counts are {cutoff['fs_missing_method_counts']} and `fail` counts are {cutoff['fs_missing_fail_counts']}.
- Train pose mask ratios: valid={schema['train_pose_masks']['valid_ratio']:.6f}, interpolated={schema['train_pose_masks']['interpolated_ratio']:.6f}.
- The code-level cutoff test excludes times after FS and drops boundary rows whose declared derivative requires a forward sample. These are contract-unit tests, not fitted model transforms.

## Code-level contract checks (not an end-to-end model pipeline)

- The standalone input-guard helper rejects `pitch_uid`, `video_id`, `game_pk`, zone/target fields and known post-pitch outcomes; it is not wired into a model pipeline because none was implemented.
- The standalone allowlist helper accepts only the configured pre-pitch context fields. Available source columns are `{schema['pre_pitch_context_allowlist_present']}`; unavailable fields are `{schema['pre_pitch_context_allowlist_missing']}`.
- This audit script uses no scalar full-motion summary or full-motion DBA path/template and creates no prediction or test score.
- The registry has direct `available_at`, `time_axis`, `fit_scope`, event and mask metadata. Recursive lineage was **not** verified.
- Thirteen framewise velocity/angle-velocity channels are identified by registry group (`speed`, `angular_velocity`). Any later FS-cutoff model must remove them or recompute them prefix-causally; no model pipeline has applied this rule yet.
- The DTW function currently checks only that supplied template IDs are a subset of Train IDs. No DTW template was built.

## E0 gate

E0 cannot pass until the missing fixed validation/test manifests and their approval/version record are supplied and audited. E1 and every later experiment remain blocked.
"""
    (REPORTS / "leakage_audit.md").write_text(text, encoding="utf-8")


def _write_coverage_report(audit, registry_result):
    missing = audit["split_evidence"]["missing_required_heldout_manifests"]
    text = f"""# RQ3 coverage report

## Execution status

| Stage | Status | Evidence |
|---|---|---|
| E0 | `BLOCKED_MISSING_DATA` | Train manifest and available source tables audited; fixed held-out manifests missing: {', '.join(missing)}. E0 gate did not pass. |
| E1 | `BLOCKED_PREDECESSOR` | No baseline implementation or fit; E0 gate failed. |
| E2 | `BLOCKED_PREDECESSOR` | No tabular model implementation or fit; E0 gate failed. |
| E3 | `BLOCKED_PREDECESSOR` | No DTW implementation/template/model fit; E0 gate failed. |
| E4 | `BLOCKED_PREDECESSOR` | No R sequence/model implementation or fit; E0 gate failed. |
| E5 | `BLOCKED_PREDECESSOR` | No K sequence/model implementation or fit; E0 gate failed. |
| E6 | `BLOCKED_PREDECESSOR` | No validation comparison, selection rule application or selection lock. |
| E7 | `BLOCKED_PREDECESSOR` | The Test manifest is missing, so no Test target analysis, prediction or score was produced. The full label/context table was read for overall cohort audit and Train joins; non-Train target values were not tabulated. |
| E8 | `PARTIAL_REPORTING_ONLY` | Source audit, status reports and E0 notebooks prepared; no RQ3 results exist. |

## Model registry (29 candidates)

| State | Count |
|---|---:|
| `DONE` | 0 |
| `FAILED` | 0 |
| `BLOCKED_MISSING_DATA` | {registry_result['blocked_count']} |
| `BLOCKED_DEPENDENCY` | 0 |
| `SKIPPED_BY_PREDEFINED_RULE` | 0 |

All 29 registry entries are `NOT_IMPLEMENTED`, with 0 attempts and no result rows. This records a missing prerequisite; it is not a claim that the candidate models were implemented or tested.

## Requirements before continuing

- `data/splits/Gerrit_Cole_FF_split_v1/validation_manifest_v1.csv`
- `data/splits/Gerrit_Cole_FF_split_v1/test_manifest_v1.csv`
- The fixed split approval/version artifact for `candidate_v1` / `Gerrit_Cole_FF_split_v1`.
- Confirmation or a delivery hash proving that the candidate `TimeSeriesProject_v2` payload is the intended non-affine RQ3 delivery.
- A registry or source lineage sufficient to verify frame dependencies recursively.

The repository does not contain `selection_lock.json` or `final_test_metrics.csv`; neither was generated.
"""
    (REPORTS / "coverage_report.md").write_text(text, encoding="utf-8")


def _write_final_conclusions():
    text = """# RQ3 conclusions (blocked before modeling)

No predictive result is available. E0 verified the received Train rows against the candidate v2 source data, but could not verify the fixed 10-game Validation and 13-game Test manifests. Per the sequential protocol, no E1–E7 model code was run and no conclusion about Context, pose, timing, DTW, original-time geometry, keypoints or model family is supported.

RQ1/RQ2 context remains unchanged: the tested geometry comparisons did not show clear zone associations, while the same-zone PKH→FS timing difference was a small exploratory signal. Neither finding implies RQ3 predictive performance.

The complete source label/context table was read for overall cohort auditing and Train joins. No Test manifest was available to join against it; no non-Train target values were tabulated or used, and no Test-target analysis, prediction or score was produced. The next work requires the missing approved split artifacts and confirmation of the v2 delivery identity, followed by a complete E0 rerun.
"""
    (REPORTS / "final_conclusions.md").write_text(text, encoding="utf-8")


def _write_run_manifest(audit):
    versions = {
        "python": platform.python_version(),
        "numpy": _version("numpy"),
        "pandas": _version("pandas"),
        "PyYAML": _version("PyYAML"),
        "pytest": _version("pytest"),
        "nbformat": _version("nbformat"),
        "nbclient": _version("nbclient"),
        "matplotlib": _version("matplotlib"),
    }
    manifest = {
        "recorded_at_utc": datetime.now(timezone.utc).isoformat(),
        "platform": platform.platform(),
        "git_branch": _git_value("branch", "--show-current"),
        "git_commit": _git_value("rev-parse", "--short", "HEAD"),
        "git_dirty": bool(_git_value("status", "--porcelain")),
        "python_and_libraries": versions,
        "audit_only": True,
        "model_fits": 0,
        "test_predictions": 0,
        "source_hashes": audit["files"],
        "split_archive_sha256": audit["split_evidence"]["split_archive_sha256"],
        "train_manifest_sha256": audit["split_evidence"]["train_manifest_sha256"],
    }
    (REPORTS / "run_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )


def write_reports(audit, lineage, train, mapped, inside_outside):
    REPORTS.mkdir(parents=True, exist_ok=True)
    write_audit_bundle(audit, lineage, train, mapped, inside_outside, REPORTS)
    registry_result, _ = _write_registry_report()
    _write_empty_ledgers()
    _write_design_decisions(audit)
    _write_leakage_report(audit)
    _write_coverage_report(audit, registry_result)
    _write_final_conclusions()
    _write_run_manifest(audit)
    return registry_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--delivery-root", default=os.environ.get("TIMESERIES_RQ3_DELIVERY"))
    parser.add_argument("--split-archive", default=os.environ.get("TIMESERIES_RQ3_SPLIT_ARCHIVE"))
    args = parser.parse_args()
    if not args.delivery_root or not args.split_archive:
        parser.error(
            "provide --delivery-root and --split-archive, or set TIMESERIES_RQ3_DELIVERY "
            "and TIMESERIES_RQ3_SPLIT_ARCHIVE"
        )
    audit, lineage, train, mapped, inside_outside = audit_candidate_delivery(
        Path(args.delivery_root), Path(args.split_archive), REPO_ROOT
    )
    registry_result = write_reports(audit, lineage, train, mapped, inside_outside)
    print("E0 audit status:", audit["audit_status"])
    print("Train rows audited:", audit["split_evidence"]["train"]["pitches"])
    print("Missing held-out manifests:", ", ".join(audit["split_evidence"]["missing_required_heldout_manifests"]))
    print("Model candidates blocked:", registry_result["blocked_count"], "of", registry_result["model_count"])
    print("Reports written under analysis/rq3_modeling/reports")


if __name__ == "__main__":
    main()
