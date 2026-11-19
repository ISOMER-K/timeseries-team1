#!/usr/bin/env python3
"""Build a readable three-pitcher table from saved follow-up results only.

This reporting step reads persisted metrics and split support. It never reads
pitch-level labels, fits models, regenerates predictions, or recalculates scores.
"""

from __future__ import annotations

import csv
from pathlib import Path


RQ3 = Path(__file__).resolve().parents[1]
REPORTS = RQ3 / "reports"
OUTPUT = REPORTS / "three_pitcher_comparison"
PLAYER_ORDER = ("Gerrit Cole", "Ohtani", "Darvish")
CONDITION_ORDER = (
    ("B1", "NONE"), ("B2", "C"), ("T05", "C+U+T_geometry"),
    ("Q06", "D"), ("Q06", "D+"), ("Q06", "R_time"), ("Q07", "K_time"),
)
CONDITIONS = {
    ("B1", "NONE"): (
        "학습 표본 클래스 비율 기준선",
        "입력 특징 없음; Train+Validation 정답 분포로 계산한 확률",
    ),
    ("B2", "C"): (
        "투구 전 경기 상황 로지스틱 회귀",
        "볼·스트라이크, 아웃, 이닝, 점수, 주자 유무, 타자·투수 좌우, 초·말 등 상황 22개 인코딩 변수",
    ),
    ("T05", "C+U+T_geometry"): (
        "경기 상황·포즈 요약 나이브 베이즈",
        "경기 상황 22개 + 포즈·관절 기하 변화 요약 204개 (총 226개)",
    ),
    ("Q06", "D"): (
        "DTW 정렬 기하 시계열 TCN",
        "DTW 정렬 기하 시계열 32프레임 × 17채널",
    ),
    ("Q06", "D+"): (
        "DTW 정렬 기하·시간 시계열 TCN",
        "DTW 정렬 기하와 시간 정보 32프레임 × 19채널",
    ),
    ("Q06", "R_time"): (
        "원래 시간축 기하 시계열 TCN",
        "원래 시간 순서의 기하·신뢰도·마스크 32프레임 × 80채널",
    ),
    ("Q07", "K_time"): (
        "관절 좌표 시계열 GRU",
        "원래 시간 순서의 관절 좌표·시간·신뢰도·마스크 32프레임 × 87채널",
    ),
}
TARGETS = {
    "zone_id": "13개 위치 구역",
    "outside": "스트라이크존 안/밖",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    fields = list(rows[0]) if rows else []
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _table(rows: list[dict[str, str]]) -> str:
    columns = (
        "선수", "모델", "입력 형태", "Test 투구/경기", "Accuracy",
        "Macro F1 (경기 Bootstrap 95% 구간)", "Balanced Accuracy", "Log Loss",
    )
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        ci = f"{float(row['macro_f1']):.3f} [{float(row['macro_f1_ci_low']):.3f}, {float(row['macro_f1_ci_high']):.3f}]"
        lines.append("| " + " | ".join((
            row["player"], row["model"], row["input"],
            f"{row['test_pitches']} / {row['test_games']}",
            f"{float(row['accuracy']):.3f}", ci,
            f"{float(row['balanced_accuracy']):.3f}",
            f"{float(row['log_loss']):.3f}",
        )) + " |")
    return "\n".join(lines)


def main() -> None:
    sources = {
        "Gerrit Cole": REPORTS / "cole_followup",
        "Ohtani": REPORTS / "multi_pitcher_followup",
        "Darvish": REPORTS / "multi_pitcher_followup",
    }
    metric_rows: list[dict[str, str]] = []
    split_rows: list[dict[str, str]] = []
    for player in PLAYER_ORDER:
        folder = sources[player]
        run = __import__("json").loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        if run.get("status") != "COMPLETED_EXPLORATORY_FOLLOWUP":
            raise ValueError(f"{player} report is not a completed follow-up: {run.get('status')}")
        if player == "Gerrit Cole":
            lock = __import__("json").loads((folder / "selection_lock.json").read_text(encoding="utf-8"))
            p_lock = lock["players"][0]
            if p_lock.get("prior_test_exposure_exclusion", {}).get("game_pk_count") != 39:
                raise ValueError("Cole corrected run is missing the 39-game prior-Test exclusion audit")
        metric_rows.extend(row for row in read_csv(folder / "test_metrics.csv") if row["player"] == player)
        split_rows.extend(row for row in read_csv(folder / "split_support.csv") if row["player"] == player)

    expected = {(player, *condition, target) for player in PLAYER_ORDER
                for condition in CONDITION_ORDER for target in TARGETS}
    observed = {(r["player"], r["model_id"], r["input_code"], r["target"]) for r in metric_rows}
    if observed != expected or len(metric_rows) != 42:
        raise ValueError(f"expected 42 unique player-condition-target rows; found {len(metric_rows)}")
    if len({(r["player"], r["model_id"], r["input_code"], r["target"], r["support"])
            for r in metric_rows}) != len(metric_rows):
        raise ValueError("duplicate model/target metric row")

    split_lookup = {(r["player"], r["split"]): r for r in split_rows}
    readable_rows = []
    for row in metric_rows:
        key = (row["model_id"], row["input_code"])
        model, input_description = CONDITIONS[key]
        if row["target"] not in TARGETS:
            raise ValueError(f"unknown target: {row['target']}")
        support = split_lookup[(row["player"], "test")]
        if int(row["support"]) != int(support["pitches"]) or int(row["test_games"]) != int(support["games"]):
            raise ValueError(f"metric and split-support mismatch for {row['player']} {key}")
        readable_rows.append({
            "player": row["player"], "model": model, "input": input_description,
            "target": TARGETS[row["target"]], "test_pitches": row["support"],
            "test_games": row["test_games"], "accuracy": row["accuracy"],
            "macro_f1": row["macro_f1"], "macro_f1_ci_low": row["macro_f1_ci_low"],
            "macro_f1_ci_high": row["macro_f1_ci_high"],
            "balanced_accuracy": row["balanced_accuracy"], "log_loss": row["log_loss"],
        })
    order_player = {name: i for i, name in enumerate(PLAYER_ORDER)}
    order_condition = {key: i for i, key in enumerate(CONDITION_ORDER)}
    readable_rows.sort(key=lambda r: (
        order_player[r["player"]],
        next(order_condition[k] for k, v in CONDITIONS.items() if v[0] == r["model"]),
        next(i for i, v in enumerate(TARGETS.values()) if v == r["target"]),
    ))

    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_csv(OUTPUT / "three_pitcher_results.csv", readable_rows)
    split_readable = []
    for row in split_rows:
        split_readable.append({
            "player": row["player"], "split": row["split"], "pitches": row["pitches"],
            "games": row["games"], "seasons": row["seasons"],
        })
    write_csv(OUTPUT / "split_summary.csv", split_readable)
    write_csv(OUTPUT / "model_input_guide.csv", [
        {"model": CONDITIONS[key][0], "input": CONDITIONS[key][1]}
        for key in CONDITION_ORDER
    ])

    lines = [
        "# Cole·Ohtani·Darvish RQ3 비교 결과",
        "",
        "이 보고서는 저장된 Test 지표와 분할 요약만 읽어 작성했습니다. 모델을 다시 fit하거나 예측을 만들거나 정답을 다시 읽지 않았습니다.",
        "",
        "## 실험 범위",
        "",
        "세 선수 모두 동일한 7개 모델 조건, 입력 표현, 두 예측 목표를 사용했습니다. 모든 결과는 각 선수의 경기 단위 Test에서 나온 기술 통계이며, 총 42개 모델×목표×선수 결과입니다.",
        "",
        "Test 표본은 원래 45fps 초과 영상에서 30fps로 통일한 PKH→FS 구간입니다. 유효 prefix는 5–32 프레임입니다. FS 검출은 전체 클립을 사용하는 후향적 이벤트 검출이므로 이 결과를 실시간 예측 성능으로 해석하지 않습니다.",
        "",
        "## 입력을 사람이 읽는 이름으로 표시",
        "",
        "| 모델 | 실제 입력 |",
        "|---|---|",
    ]
    for key in CONDITION_ORDER:
        model, desc = CONDITIONS[key]
        lines.append(f"| {model} | {desc} |")
    lines += [
        "",
        "Train+Validation에서만 결측 처리기·인코더·스케일러·DTW 템플릿·클래스 가중치와 모델 가중치를 적합했습니다. TCN/GRU는 고정 20 epoch로 학습했습니다.",
        "",
        "## 경기 단위 표본 분할",
        "",
        "| 선수 | 구분 | 투구 수 | 경기 수 | 시즌 |",
        "|---|---|---:|---:|---|",
    ]
    for row in split_readable:
        label = {"train": "Train", "validation": "Validation", "test": "Test"}[row["split"]]
        lines.append(f"| {row['player']} | {label} | {row['pitches']} | {row['games']} | {row['seasons']} |")
    lines += [
        "",
        "모든 투구는 `game_pk`를 SHA-256으로 해시해 경기 단위로 배정했습니다. Ohtani와 Darvish는 해시 구분자 `rq3_external_group_split_v1`로 나눴습니다. Cole의 경우 과거 E7 Test 정답이 이미 열린 경기와, 독립성 감사가 끝나기 전에 실행한 파일럿 Test 경기까지 합쳐 39경기를 새 코호트에서 제외하고, 남은 경기에는 `rq3_external_group_split_v2`를 적용했습니다. 이는 과거 Test 결과가 새 Cole 학습·평가에 섞이지 않도록 한 조치입니다. 제외 목록과 분할 잠금은 Cole 보고서 폴더에 있습니다.",
        "",
        "Cole 파일럿은 과거 E7 Test 181개 투구가 개발 분할에 들어간 사실이 확인되어 최종 비교에서 제외했고, 원자료는 감사용으로 보존했습니다. 본 보고서는 수정 분할의 결과만 사용합니다.",
        "",
        "## Cole 전처리 차이와 데이터 출처",
        "",
        "Cole 원본 매니페스트에는 사람의 최종 검토가 완료된 행이 없었습니다 (`needs_review` 5,979개, `failed` 152개). 원본 파일은 수정하지 않았습니다. 기존 전처리 함수를 실행하기 위해 격리된 임시 매니페스트에서 키포인트 존재 여부에 따라 처리 상태를 정규화했고, 던지는 손이 비어 있던 행은 같은 행의 `p_throws=R`로 채웠습니다. 이 처리는 사람의 품질 승인을 뜻하지 않습니다. 자동 triage 기준 분포는 키포인트가 있는 5,963개 전체에서 계산하고 기존 motion flag로 다시 분류했으며, 이후의 기하·화면·이벤트·prefix 선별 규칙을 적용했습니다. 따라서 동일한 7개 모델 조건을 썼지만 선수별 선행 품질 선별 이력은 완전히 같지 않습니다. 이 차이 때문에 선수 간 점수 차이를 선수 능력 순위로 해석하면 안 됩니다.",
        "",
        "Test zone 정답은 공식 Baseball Savant Statcast 자료에서 얻었습니다. Gerrit Cole MLBAM ID 543037, 2013–2023 FF/SI 자료를 `game_pk`, 타석 번호, 투구 번호, 투수 ID, 구종, 날짜로 투구 메타데이터와 대조했습니다. 6,131개 catalog 투구 중 6,129개가 고유한 공식 행에 연결됐고 2개는 정확한 일치 행이 없어 제외됐습니다. 연결 표에는 투구 ID와 공식 CSV 행 번호만 저장했으며, Test zone 값은 target-free 예측을 저장한 다음 평가 단계에서 읽었습니다. 공식 CSV SHA-256은 `3d2dc9ba2459689fe6eeffa98431564173c1590ae40d9eadaf5962bafd5da15a`입니다. [공식 Baseball Savant Statcast Search](https://baseballsavant.mlb.com/statcast_search). 원본 Keypoint 파일은 저장소 외부의 로컬 dataset에서 읽었고 어떤 파일도 덮어쓰지 않았습니다.",
        "",
        "## 13개 위치 구역 분류",
        "",
        "Macro F1은 고정 13개 클래스 기준입니다. Test에 실제 나오지 않은 클래스도 0점으로 반영되므로 희소 구역의 영향이 큽니다. Bootstrap 구간은 경기 단위 2,000회 재표집의 Macro F1 95% 구간입니다.",
        "",
    ]
    lines.append(_table([r for r in readable_rows if r["target"] == TARGETS["zone_id"]]))
    lines += [
        "",
        "## 스트라이크존 안/밖 분류",
        "",
        "안쪽은 Statcast 원시 zone 1–9, 바깥은 zone 11–14입니다. Accuracy가 Macro F1보다 높으면 다수 클래스에 대한 정답률이 높아도 두 클래스 균형 성능은 낮을 수 있습니다.",
        "",
    ]
    lines.append(_table([r for r in readable_rows if r["target"] == TARGETS["outside"]]))
    lines += [
        "",
        "## 해석과 한계",
        "",
        "- 표의 Test 표본 수와 경기 수를 함께 보세요. 선수별 Test 크기가 서로 달라 점수를 직접적인 선수 간 능력 순위로 해석할 수 없습니다.",
        "- Test 정답은 예측 파일을 저장한 뒤 읽었습니다. Test 결과를 보고 모델·입력·하이퍼파라미터를 변경하지 않았습니다.",
        "- Ohtani/Darvish의 공식 자료 범위 점검에서 전체 zone 분포를 분할 고정 전에 살펴본 이력이 있어 전체 비교는 탐색적입니다.",
        "- Cole의 수정 Test 경기들은 과거 E7 Test 정답이 노출된 경기와 파일럿 Test 접근 경기에서 제외됐습니다. 다만 Cole의 과거 E7 Test 노출 이력 자체와 전체 자료 사전 분포 점검이 있으므로 확증적 평가라고 부르지 않습니다.",
        "- 13개 구역 결과의 클래스 불균형, 일부 조건의 높은 Log Loss, 넓은 경기 Bootstrap 구간은 원본 값 그대로 보존했습니다. 이 표는 Test 결과를 이용한 모델 선택을 제안하지 않습니다.",
        "",
        "## 재현 및 세부 감사 파일",
        "",
        "- `three_pitcher_results.csv`: 사람이 읽는 모델·입력·목표 이름과 42개 결과의 전체 정밀도.",
        "- `split_summary.csv`: 선수별 분할 크기와 포함 시즌.",
        "- `model_input_guide.csv`: 모델 입력의 쉬운 설명.",
        "- `../cole_followup/`: 수정 Cole 모델별 지표, Test 예측, Bootstrap, 분할 잠금 및 정답 접근 감사.",
        "- `../cole_followup_pilot_superseded/`: 독립성 감사에서 제외된 파일럿과 사유 기록.",
        "- `../multi_pitcher_followup/`: 기존 Ohtani/Darvish 상세 결과 및 원시 감사 산출물.",
        "",
    ]
    (OUTPUT / "README.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {len(readable_rows)} readable result rows to {OUTPUT}")


if __name__ == "__main__":
    main()
