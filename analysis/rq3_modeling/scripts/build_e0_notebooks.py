"""Create the E0 notebooks with a Python 3.9+ standard-library writer."""

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
NOTEBOOKS = ROOT / "notebooks"


def markdown(source):
    return {"cell_type": "markdown", "metadata": {}, "source": source.splitlines(keepends=True)}


def code(source):
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": source.splitlines(keepends=True),
    }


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
    print("wrote", path.relative_to(ROOT.parent.parent))


def main():
    bootstrap = code("""from pathlib import Path
import json

working = Path.cwd()
repo_root = next((p for p in (working, *working.parents)
                  if (p / "analysis/rq3_modeling/reports/data_audit.json").is_file()), None)
if repo_root is None:
    raise FileNotFoundError("저장소 루트와 E0 data_audit.json을 찾지 못했습니다.")
rq3_root = repo_root / "analysis/rq3_modeling"
""")
    write("00_environment_and_plan.ipynb", [
        markdown("""# RQ3 E0 | 환경과 실행 계획

## 연구 질문

투구 전 맥락에 2D 포즈의 자세·움직임·실제 PKH→FS 시간을 추가하면, 한 번도 보지 못한 경기의 13-zone 위치 예측이 개선되는가? 이 노트북은 모델 선택과 실험 전에 자료 버전, 고정 split, 누수 경계를 확인합니다.

## 입력과 이 노트북의 목적

- 대상: Gerrit Cole, 2022–2023 FF, 기대 feature cohort 1,622투구 / 66경기.
- Train만 현재 ZIP에서 확인할 수 있습니다. Validation/Test 고정 manifest가 없으면 단계 E0에서 중단합니다.
- cutoff는 검출 FS까지인 회고적 관측입니다. FS 검출은 전체 클립의 BR* 정보를 참조합니다.
- 여기서는 source audit 요약과 환경만 읽습니다. 모델을 fit하거나 점수·예측을 만들지 않습니다.

## 실행 조건

보고서는 저장소의 `analysis/rq3_modeling/reports/`에 있습니다. 원본 파일을 다시 감사하려면 `TIMESERIES_RQ3_DELIVERY` 및 `TIMESERIES_RQ3_SPLIT_ARCHIVE` 환경 변수를 설정하고, README의 E0 audit 명령을 실행하세요. 현재 고정 split 누락으로 E1 이후 실험은 닫혀 있습니다.
"""),
        code("""from pathlib import Path
import json
import platform
import sys

working = Path.cwd()
repo_root = next((p for p in (working, *working.parents)
                  if (p / "analysis/rq3_modeling/reports/data_audit.json").is_file()), None)
if repo_root is None:
    raise FileNotFoundError("저장소 루트와 analysis/rq3_modeling/reports/data_audit.json을 찾지 못했습니다.")
rq3_root = repo_root / "analysis/rq3_modeling"
audit = json.loads((rq3_root / "reports/data_audit.json").read_text(encoding="utf-8"))

print("Python:", sys.version.split()[0])
print("Platform:", platform.platform())
print("Audit status:", audit["audit_status"])
print("E0 passed:", audit["e0_passed"])
print("Primary target: 13-zone Savant raw zones 1–9, 11–14 -> zone_id 0–12")
print("Cutoff: detected FS, retrospective")
print("Test predictions created:", audit["split_evidence"]["test"]["predictions_or_scores_created"])
"""),
        code("""registry_path = rq3_root / "reports/experiment_registry.csv"
with registry_path.open(encoding="utf-8", newline="") as source:
    rows = list(__import__("csv").DictReader(source))
blocked = sum(row["status"] == "BLOCKED_MISSING_DATA" for row in rows)
not_implemented = sum(row["implementation_status"] == "NOT_IMPLEMENTED" for row in rows)
attempts = sum(int(row["attempt_count"]) for row in rows)
print(f"Model registry: {len(rows)} entries; blocked={blocked}; not implemented={not_implemented}; attempts={attempts}")
print("No experiment stage after E0 is run in this notebook.")
"""),
    ])

    write("01_data_split_qc.ipynb", [
        markdown("""# RQ3 E0 | 데이터·split·QC

## 질문과 감사 기준

고정 `game_pk` split이 43/10/13경기, 1,040/249/333투구로 서로 분리되는가? Zone 라벨이 13개 값으로 올바르게 매핑되는가? 각 PKH/FS 이벤트가 원래 프레임과 시각에 대응하는가? 이 단계에서는 라벨을 Train 감사에만 사용하고, 모델 점수를 만들지 않습니다.

## 현재 확인된 범위

받은 archive에는 Train manifest만 있습니다. 모든 1,040 Train pitch가 candidate v2의 labels, events, pose, unsmoothed geometry ID와 연결됐습니다. FS는 28개 Train pitch에서 검출 값이 없었습니다. Validation/Test manifest가 빠져 E0 gate는 차단 상태입니다.

## 해석

아래 그래프는 Train target support와 이벤트 검출 자료의 QA만 보여 줍니다. 이는 모델 성능, validation 성능 또는 test 결과가 아닙니다. E0 전제 자료가 채워질 때까지 다음 실험 단계로 진행하지 않습니다.
"""),
        bootstrap,
        code("""import csv
import json

reports = rq3_root / "reports"
audit = json.loads((reports / "data_audit.json").read_text(encoding="utf-8"))
train = audit["split_evidence"]["train"]
cutoff = audit["source_schema"]["train_event_cutoff_mapping"]
print("E0:", audit["audit_status"])
print("Train:", train["pitches"], "pitches /", train["games"], "games")
source_schema = audit["source_schema"]
print("Feature cohort ID intersection:", source_schema["feature_cohort_2022_2023_ff_ids"],
      "pitches /", source_schema["feature_cohort_2022_2023_ff_games"], "games")
print("Season counts:", train["season_counts"])
print("13-zone map matches:", train["expected_zone_mapping_matches"], "/", train["pitches"])
print("Train target support (zone_id):", train["zone_support"])
print("Recorded inside/outside support:", train["inside_outside_support"])
print("PKH source frame matches:", cutoff["pkh_frame_match"], "/", cutoff["pkh_frame_checked"])
print("FS source frame matches:", cutoff["fs_frame_match"], "/", cutoff["fs_frame_checked"])
print("Train pitches with missing FS:", cutoff["fs_missing"])
print("Missing fixed manifests:", audit["split_evidence"]["missing_required_heldout_manifests"])
print("No per-zone Validation/Test support or score was computed.")
"""),
        code("""import csv
from pathlib import Path
import matplotlib.pyplot as plt
from IPython.display import display

reports = rq3_root / "reports"
figure_dir = reports / "figures"
figure_dir.mkdir(parents=True, exist_ok=True)
with (reports / "split_support.csv").open(encoding="utf-8", newline="") as source:
    support = list(csv.DictReader(source))
zone_rows = [row for row in support if row["target"] == "13_zone"]
raw_zones = [1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]
zone_rows.sort(key=lambda row: int(row["zone_id"]))
counts = [int(row["pitches"]) for row in zone_rows]

fig, ax = plt.subplots(figsize=(10, 4.2))
bars = ax.bar([str(zone) for zone in raw_zones], counts, color="#2864a5")
ax.bar_label(bars, padding=2, fontsize=8)
ax.set(title="Train only: Savant 13-zone label support", xlabel="Raw zone", ylabel="Pitch count")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(figure_dir / "train_zone_support.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("Saved reports/figures/train_zone_support.png; this plot uses Train targets only. Non-Train targets were not tabulated.")
"""),
        code("""import json
import matplotlib.pyplot as plt
from IPython.display import display

audit = json.loads((rq3_root / "reports/data_audit.json").read_text(encoding="utf-8"))
cutoff = audit["source_schema"]["train_event_cutoff_mapping"]
present = cutoff["fs_coverage_train"]
missing = cutoff["fs_missing"]
pkh = cutoff["pkh_frame_checked"]

fig, ax = plt.subplots(figsize=(7.2, 3.8))
labels = ["PKH mapped", "FS mapped", "FS missing"]
values = [pkh, present, missing]
colors = ["#2864a5", "#2d8a66", "#c45656"]
bars = ax.bar(labels, values, color=colors)
ax.bar_label(bars, padding=3)
ax.set(title="Train only: event-frame audit (not model coverage)", ylabel="Pitch count")
ax.grid(axis="y", alpha=0.2)
fig.tight_layout()
fig.savefig(rq3_root / "reports/figures/train_event_coverage.png", dpi=160, bbox_inches="tight")
display(fig)
plt.close(fig)
print("Event mapping is exact for available source frames; the missing-FS count is reported separately.")
"""),
        markdown("""## 누수·표현 한계

- `game_pk`, pitch/video ID, zone/outcome 변수는 model X에 금지됩니다.
- Context는 pre-pitch allowlist만 허용합니다. 실제 소스 컬럼 중 제공되지 않은 맥락은 보고서에 따로 기록했습니다.
- 13개 velocity/angular-velocity 채널은 `np.gradient` 계열로 FS 뒤 샘플을 참조할 수 있습니다. 향후 모델 입력에서는 제거하거나 cutoff prefix 안에서 재계산해야 합니다.
- Feature dictionary는 직접적인 `available_at`, `fit_scope`, event, mask 메타데이터를 제공하지만 recursive lineage를 증명하지 않습니다. DTW template는 아직 만들지 않았습니다.
- FS 검출은 전체 클립을 참고한 회고적 이벤트입니다. 온라인/실시간 예측으로 해석하지 않습니다.
"""),
    ])

    write("02_baselines.ipynb", [
        markdown("""# RQ3 E1 | Baseline gate

## 목적

이 노트북은 B0–B3를 학습하지 않습니다. E0가 통과했는지만 표시해 순차 실행 규칙을 지킵니다. 현재 Train manifest만 있고 Validation/Test manifest가 없어 E0가 막혀 있습니다.

## 입력·해석

필요한 입력은 고정된 43/10/13 경기 split과 pre-pitch context 및 detected-FS PKH→FS timing입니다. Gate가 막히면 점수·예측을 만들지 않고 중단합니다. Gate가 풀려도 이 체크 전용 노트북 자체는 baseline 구현을 제공하지 않습니다.
"""),
        bootstrap,
        code("""import json

audit = json.loads((rq3_root / "reports/data_audit.json").read_text(encoding="utf-8"))
missing = audit["split_evidence"]["missing_required_heldout_manifests"]
if not audit["e0_passed"]:
    print("BLOCKED: E0 did not pass; baseline models were not fit.")
    print("Missing fixed manifests:", missing)
    print("No probabilities, predictions, metrics, or Test-target analysis were produced.")
else:
    print("E0 gate passed, but B0–B3 are not implemented in this audit-only checkout.")
    print("This notebook still does not fit or select a model.")
"""),
    ])


if __name__ == "__main__":
    main()
