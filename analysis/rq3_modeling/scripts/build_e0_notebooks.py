"""Build the two E0 evidence notebooks with the Python standard library."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {"cell_type": "code", "execution_count": None, "metadata": {}, "outputs": [], "source": source.splitlines(keepends=True)}


def notebook(cells):
    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def write(name, cells):
    NOTEBOOKS.mkdir(parents=True, exist_ok=True)
    path = NOTEBOOKS / name
    path.write_text(json.dumps(notebook(cells), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print("wrote", path.name)


BOOTSTRAP = """import json
import os
from pathlib import Path

working = Path.cwd()
repo_root = next((p for p in (working, *working.parents)
                  if (p / "analysis/rq3_modeling/reports/data_audit.json").is_file()), None)
if repo_root is None:
    raise FileNotFoundError("저장소 루트에서 E0 data_audit.json을 찾지 못했습니다.")
rq3_root = repo_root / "analysis/rq3_modeling"
reports = rq3_root / "reports"
audit = json.loads((reports / "data_audit.json").read_text(encoding="utf-8"))
"""


def main():
    write("00_environment_and_plan.ipynb", [
        markdown("""# RQ3 E0 | 환경, 출처와 단계 계획

## 연구 질문

투구 전 맥락에 2D 포즈의 자세·움직임·실제 PKH→FS 시간을 추가하면, 새 경기의 13-zone 위치 예측이 개선되는가? 이 노트북은 모델 실행 전에 고정 split, 원자료 계보, FS cutoff, 누수 계약을 확인합니다.

## E0 결정

- 사용자 확정 split v1: Train 43경기/1,040투구, Validation 10/249, Test 13/333.
- 분석 cutoff: 원래 PKH 이벤트부터 전체 영상에서 검출한 FS까지. 이벤트 위치는 회고적 메타데이터이며 pose 값은 FS에서 자른 뒤 per-pitch로 다시 구성합니다.
- FS 없음: Train 28, Validation 38, Test 12 pitch. 해당 투구는 FS cutoff 분석에서만 데이터 가용성 기준으로 제외됩니다.
- Test target 값은 읽거나 support를 계산하지 않았습니다.

## 현재 단계

E0 데이터와 prefix 계약은 독립 검토를 통과했습니다. E1 B0–B3는 별도 `02_baselines.ipynb`에서 Train/Validation으로 실행합니다. 이 노트북은 예측·모델 fit·Validation score·Test score를 만들지 않습니다.

원본을 다시 감사할 때 `TIMESERIES_RQ3_DELIVERY`, `TIMESERIES_RQ3_SPLIT_DIRECTORY`, `TIMESERIES_RQ3_SPLIT_ARCHIVE` 경로 환경 변수를 설정하고 README의 `run_fixed_e0_audit.py` 명령을 사용합니다.
"""),
        code(BOOTSTRAP + """
import platform
import sys

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Branch:", audit["execution"]["git_branch"])
print("E0 status:", audit["audit_status"])
print("E0 passed:", audit["e0_passed"])
print("Model fits in the read-only E0 audit:", audit["model_fits"])
print("Validation scores in the read-only E0 audit:", audit["validation_scores"])
print("Test predictions:", audit["test_predictions"])
print("Test target values parsed:", audit["test_target_values_parsed"])
e1_path = reports / "e1_summary.json"
if e1_path.is_file():
    e1 = json.loads(e1_path.read_text(encoding="utf-8"))
    print("E1 status:", e1["status"], "completed fits:", e1["completed_model_target_input_fits"])
    print("E1 Test predictions:", e1["test_predictions"])
"""),
        code("""import csv

with (reports / "experiment_registry.csv").open(encoding="utf-8", newline="") as source:
    registry = list(csv.DictReader(source))
print(f"Registry: {len(registry)} candidates; all are NOT_IMPLEMENTED with 0 attempts.")
print("Current state:", {state: sum(row["status"] == state for row in registry)
                          for state in sorted({row["status"] for row in registry})})
print("E1 begins only after independent review of this E0 evidence.")
"""),
    ])

    write("01_data_split_qc.ipynb", [
        markdown("""# RQ3 E0 | Split, 라벨과 prefix QC

## 체크할 내용

고정 game split이 사용자 결정과 일치하는지, PKH/FS 이벤트가 source frame/time에 매핑되는지, FS 이후 데이터 변화가 prefix 값·mask·normalization에 영향을 주지 않는지 확인합니다. Test는 membership, event, source ID만 확인합니다. Test target 값과 class support는 읽지 않았습니다.

## 범위

- Train/Validation target은 zone mapping과 eligible class support 확인에 사용합니다.
- Test manifest는 ID membership 열만 읽습니다. Test target 열 및 `zone_support_v1.csv`는 파싱하지 않습니다.
- 현존 `frame_keep`, `xy_unsmoothed`, `pose.A`, all-data feature 배열과 game-level scale은 모델 입력에 쓰지 않습니다.
- 아래 그림은 데이터 QC입니다. 모델 성능이나 예측 결과가 아닙니다.
"""),
        code(BOOTSTRAP + """
split = audit["split_evidence"]
prefix = audit["prefix_reconstruction"]
print("Split counts:", split["split_counts"])
print("Total:", split["total_pitches"], "pitches /", split["total_games"], "games")
print("Pitch overlap:", split["pitch_uid_overlap_counts"])
print("Video overlap:", split["video_id_overlap_counts"])
print("Game overlap:", split["game_overlap_counts"])
print("ZIP Train bytes match:", split["zip_train_bytes_match"])
print("Approved source hashes match:", split["approved_input_hashes_match"])
print("FS available:", prefix["prefix_ready_by_split"])
print("FS missing:", prefix["fs_missing_by_split"])
print("Post-FS mutation invariance checks:", prefix["post_fs_perturbation_invariance_tests_passed"],
      "passed; failures:", prefix["post_fs_perturbation_invariance_failures"])
print("Test target values parsed:", audit["test_target_values_parsed"])
print("Prefix QC:", {name: prefix["per_split_counts"][name] for name in ("train", "validation", "test")})
"""),
        code("""import csv
from IPython.display import display

with (reports / "split_support.csv").open(encoding="utf-8", newline="") as source:
    support = list(csv.DictReader(source))
with (reports / "prefix_qc_by_split.csv").open(encoding="utf-8", newline="") as source:
    qc = list(csv.DictReader(source))
display(support)
display(qc)
print("Test target support is intentionally absent from split_support.csv.")
"""),
        code("""import matplotlib.pyplot as plt
from IPython.display import display

import csv

with (reports / "split_support.csv").open(encoding="utf-8", newline="") as source:
    support = list(csv.DictReader(source))
zone = [row for row in support if row["target"] == "13_zone"]
zone.sort(key=lambda row: int(row["zone_id"]))
raw_zones = [value + (1 if value < 9 else 2) for value in range(13)]
train_counts = [int(next(row["pitches"] for row in zone if row["split"] == "train" and int(row["zone_id"]) == z)) for z in range(13)]
validation_counts = [int(next(row["pitches"] for row in zone if row["split"] == "validation" and int(row["zone_id"]) == z)) for z in range(13)]
positions = list(range(len(raw_zones)))
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.bar([value - .18 for value in positions], train_counts, width=.36, color="#2864a5", label="Train")
ax.bar([value + .18 for value in positions], validation_counts, width=.36, color="#52a67a", label="Validation")
ax.set_xticks(positions, [str(value) for value in raw_zones])
ax.legend(frameon=False)
ax.set(title="FS eligible 13-zone support: Train and Validation", xlabel="Savant raw zone", ylabel="Pitch count")
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(reports / "figures/eligible_train_validation_zone_support.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("Only Train/Validation targets are shown; Test labels are not loaded.")
"""),
        code("""import matplotlib.pyplot as plt
from IPython.display import display
import csv

with (reports / "prefix_qc_by_split.csv").open(encoding="utf-8", newline="") as source:
    qc = list(csv.DictReader(source))
fig, ax = plt.subplots(figsize=(7.5, 4))
x = range(len(qc))
ax.bar([i - .18 for i in x], [int(row["fs_prefix_ready"]) for row in qc], width=.36, label="FS available", color="#2d8a66")
ax.bar([i + .18 for i in x], [int(row["fs_missing"]) for row in qc], width=.36, label="FS missing", color="#c45656")
ax.set_xticks(list(x), [row["split"].title() for row in qc])
ax.set(title="Event availability by fixed split", ylabel="Pitch count")
ax.legend(frameon=False)
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(reports / "figures/fs_prefix_coverage_by_split.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("The Test bars use event availability metadata only, not targets.")
"""),
        code("""import matplotlib.pyplot as plt
from IPython.display import display

shift = audit["prefix_reconstruction"]["event_boundary_shift_sensitivity_train_validation_only"]
labels = ["FS − 1 frame", "FS + 1 frame"]
values = [shift["-1"]["cutoff_frame_normalized_coordinate_mae_median"],
          shift["1"]["cutoff_frame_normalized_coordinate_mae_median"]]
fig, ax = plt.subplots(figsize=(6.6, 3.8))
bars = ax.bar(labels, values, color=["#7b65a8", "#d18a42"])
ax.bar_label(bars, fmt="%.4f", padding=3)
ax.set(title="Boundary-shift QC on Train and Validation cutoffs", ylabel="Median endpoint normalized-coordinate MAE")
ax.grid(axis="y", alpha=.2)
fig.tight_layout()
fig.savefig(reports / "figures/fs_boundary_shift_sensitivity.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("Per-pitch counts:", {key: value["tested_pitch_count"] for key, value in shift.items()})
"""),
        code("""import os
from pathlib import Path
import sys
import numpy as np
import csv
import matplotlib.pyplot as plt
from IPython.display import display
sys.path.insert(0, str(rq3_root / "src"))
from prefix_data import ROLE_JOINTS, prepare_fs_prefix

delivery_root = Path(os.environ["TIMESERIES_RQ3_DELIVERY"])
split_directory = Path(os.environ["TIMESERIES_RQ3_SPLIT_DIRECTORY"])
with (split_directory / "train_manifest_v1.csv").open(encoding="utf-8", newline="") as source:
    train_ids = sorted(row["video_id"] for row in csv.DictReader(source))
with (delivery_root / "data/runs/gerrit_cole_v2/s4_events.csv").open(encoding="utf-8", newline="") as source:
    events_by_video = {row["video_id"]: row for row in csv.DictReader(source)}
example = next(video_id for video_id in train_ids
               if video_id in events_by_video and events_by_video[video_id]["fs_idx"])
event = events_by_video[example]
with np.load(delivery_root / "data/runs/gerrit_cole_v2/clean" / f"{example}.npz", allow_pickle=False) as clean:
    pose = prepare_fs_prefix(
        clean["xy_raw"], clean["sc"], clean["timestamps_sec"], clean["frame_indices"], int(float(event["fs_idx"])),
        event_pkh_idx=int(float(event["pkh_idx"])),
        event_onset_idx=int(float(event["onset_idx"])) if event["onset_idx"] else None,
        resample_method=str(clean["resample_method"].item()),
        joint_names=clean["joint_names"].astype(str), throws=str(clean["throws"].item()),
        expected_fs_frame=float(event["fs_frame"]), expected_fs_time_sec=float(event["t_fs"]), fps=float(clean["fps"].item()),
    )
start = pose.pkh_idx
time_ms = (pose.timestamps_sec[start:] - pose.timestamps_sec[start]) * 1000
selected_joints = {"glove_shoulder": 0, "throw_shoulder": 1, "lead_knee": 8, "lead_ankle": 10}
fig, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
for name, joint in selected_joints.items():
    series = pose.normalized_xy[start:, joint]
    axes[0].plot(time_ms, series[:, 0], label=name)
    axes[1].plot(time_ms, series[:, 1], label=name)
for ax in axes:
    ax.axvline(0, color="#444", linestyle="--", linewidth=1, label="PKH" if ax is axes[0] else None)
    ax.axvline((pose.cutoff_time_sec - pose.timestamps_sec[start]) * 1000,
               color="#c45656", linestyle="--", linewidth=1, label="FS" if ax is axes[0] else None)
    ax.grid(alpha=.2)
axes[0].set_ylabel("Normalized x")
axes[1].set_ylabel("Normalized y")
axes[1].set_xlabel("Milliseconds since source PKH event")
axes[0].set_title("One deterministic Train pitch: prefix-rebuilt pose only (target unused)")
axes[0].legend(ncol=3, frameon=False)
fig.tight_layout()
fig.savefig(reports / "figures/prefix_geometry_time_example.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("Example uses Train membership only; no label or Test data was loaded.")
"""),
        markdown("""## 누수 범위와 다음 gate

- source PKH/onset/FS는 handoff에서 retrospective full-clip event metadata로 규정되어 있습니다. 좌표는 detected FS를 포함한 prefix만 사용합니다.
- prefix helper는 crop 후 confidence filter, spike QC, 시간 제한 short-gap interpolation, prefix-local onset diagnostic, per-pitch stance/PKH torso scale과 PKH pelvis origin을 다시 계산합니다.
- `game_median`, full-clip `frame_keep`, full-clip imputation, centered smoothing, pose `A`, full-motion features, all-data DTW template는 사용하지 않습니다.
- Raw keypoint v1 파일 byte comparison은 불가능했습니다. Source manifest SHA-256과 config, source code/log, `xy_raw` schema, decimate/mapping 일치만 확인했습니다.
- DTW는 아직 구현되지 않았습니다. E3 전에 Train-only template/fit 범위 및 future-mutation 회귀검사를 실제 구현에서 통과해야 합니다.
- E0 독립 검토 뒤 E1은 B0–B3 Train/Validation 기준을 실행합니다. 이 노트북은 E0 감사 재실행 용도이며 baseline model은 `02_baselines.ipynb`에서 실행합니다.
"""),
    ])

if __name__ == "__main__":
    main()
