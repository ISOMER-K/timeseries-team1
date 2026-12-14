#!/usr/bin/env python3
"""Build human-readable, aggregate RQ3 comparison artifacts from saved results.

This reporting step only reads persisted summaries, fit diagnostics, and split
metadata. It never opens pitch-level predictions or labels, fits a model,
generates predictions, or recalculates a score.
"""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import datetime, timezone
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
    ("B1", "NONE"): {
        "model": "학습 표본 클래스 비율 기준선",
        "algorithm": "클래스 비율 기준선",
        "input": "입력 특징 없음. Train+Validation의 클래스 비율을 확률로 사용",
        "shape": "특징 0개; 학습 클래스 확률",
        "feature_count": 0,
        "count_semantics": "모델 입력 특징 수",
    },
    ("B2", "C"): {
        "model": "투구 전 경기 상황 로지스틱 회귀",
        "algorithm": "다항 로지스틱 회귀",
        "input": "투구 전 볼·스트라이크, 아웃, 이닝, 점수, 1·2·3루 점유, 타자 타석 방향, 투수 투구 손, 초·말을 인코딩한 경기 상황",
        "shape": "투구당 벡터 22개 값",
        "feature_count": 22,
        "count_semantics": "투구당 입력 벡터 차원",
    },
    ("T05", "C+U+T_geometry"): {
        "model": "경기 상황·포즈 요약 나이브 베이즈",
        "algorithm": "Gaussian Naive Bayes",
        "input": "경기 상황 인코딩 22개 + 포즈·관절 기하 변화 요약 204개; 합계 226개 값",
        "shape": "투구당 벡터 226개 값",
        "feature_count": 226,
        "count_semantics": "투구당 입력 벡터 차원",
    },
    ("Q06", "D"): {
        "model": "DTW 정렬 기하 시계열 TCN",
        "algorithm": "Temporal Convolutional Network (TCN)",
        "input": "DTW로 정렬한 투구 동작의 기하 표현",
        "shape": "투구당 32 프레임 × 17 채널",
        "feature_count": 17,
        "count_semantics": "프레임마다 입력 채널 수",
    },
    ("Q06", "D+"): {
        "model": "DTW 정렬 기하·시간 시계열 TCN",
        "algorithm": "Temporal Convolutional Network (TCN)",
        "input": "DTW로 정렬한 기하 표현에 시간 정보를 더한 시계열",
        "shape": "투구당 32 프레임 × 19 채널",
        "feature_count": 19,
        "count_semantics": "프레임마다 입력 채널 수",
    },
    ("Q06", "R_time"): {
        "model": "원래 시간축 기하 시계열 TCN",
        "algorithm": "Temporal Convolutional Network (TCN)",
        "input": "원래 시간 순서의 기하·신뢰도·보간·프레임 마스크 정보",
        "shape": "투구당 32 프레임 × 80 채널",
        "feature_count": 80,
        "count_semantics": "프레임마다 입력 채널 수",
    },
    ("Q07", "K_time"): {
        "model": "관절 좌표 시계열 GRU",
        "algorithm": "Gated Recurrent Unit (GRU)",
        "input": "원래 시간 순서의 관절 좌표·시간·신뢰도·프레임 마스크 정보",
        "shape": "투구당 32 프레임 × 87 채널",
        "feature_count": 87,
        "count_semantics": "프레임마다 입력 채널 수",
    },
}
TARGETS = {
    "zone_id": "13개 위치 구역",
    "outside": "스트라이크존 안/밖 위치",
}
TARGET_DEFINITIONS = {
    "zone_id": "Statcast 원시 zone 1–9 및 11–14를 13개 클래스로 분류",
    "outside": "zone 1–9=안(0), zone 11–14=밖(1); 심판의 스트라이크 판정이 아님",
}
RAW_ZONE_ORDER = (1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)
METRIC_LABELS = {
    "accuracy": "Accuracy",
    "macro_f1": "Macro F1",
    "balanced_accuracy": "Balanced Accuracy",
    "log_loss": "Log Loss",
}
PLAYER_SOURCE = {
    "Gerrit Cole": REPORTS / "cole_followup",
    "Ohtani": REPORTS / "multi_pitcher_followup",
    "Darvish": REPORTS / "multi_pitcher_followup",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError(f"refusing to write an empty report: {path.name}")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _float(value: str | float | int) -> float:
    return float(value)


def _fmt(value: str | float | int, digits: int = 3) -> str:
    return f"{_float(value):.{digits}f}"


def _metric_with_ci(row: dict, metric: str) -> str:
    return (
        f"{_fmt(row[metric])} "
        f"[{_fmt(row[f'{metric}_ci_low'])}, {_fmt(row[f'{metric}_ci_high'])}]"
    )


def _table(rows: list[dict]) -> str:
    columns = (
        "선수", "모델", "입력 크기", "Test 투구/경기", "Accuracy [95% 구간]",
        "Macro F1 [95% 구간]", "Balanced Accuracy [95% 구간]", "Log Loss [95% 구간]",
    )
    lines = ["| " + " | ".join(columns) + " |", "|" + "|".join(["---"] * len(columns)) + "|"]
    for row in rows:
        lines.append("| " + " | ".join((
            row["player"], row["model"], row["input_shape"],
            f"{row['test_pitches']} / {row['test_games']}",
            _metric_with_ci(row, "accuracy"), _metric_with_ci(row, "macro_f1"),
            _metric_with_ci(row, "balanced_accuracy"), _metric_with_ci(row, "log_loss"),
        )) + " |")
    return "\n".join(lines)


def _input_meta(model_id: str, input_code: str) -> dict:
    try:
        return CONDITIONS[(model_id, input_code)]
    except KeyError as exc:
        raise ValueError(f"unknown saved model/input combination: {model_id}/{input_code}") from exc


def _target_name(target: str) -> str:
    try:
        return TARGETS[target]
    except KeyError as exc:
        raise ValueError(f"unknown saved target: {target}") from exc


def _class_labels(target: str, class_id: str | int, raw_zone: str | int | float | None) -> tuple[str, str, str]:
    index = int(float(class_id))
    if target == "outside":
        if index not in (0, 1):
            raise ValueError(f"unexpected inside/outside class id {index}")
        label = "스트라이크존 안" if index == 0 else "스트라이크존 밖"
        return label, str(index), ""
    if target != "zone_id" or not 0 <= index < len(RAW_ZONE_ORDER):
        raise ValueError(f"unexpected 13-zone class id {index} for {target}")
    expected_raw = RAW_ZONE_ORDER[index]
    if raw_zone not in (None, "", "nan", "NaN") and int(float(raw_zone)) != expected_raw:
        raise ValueError(f"class id {index} and raw zone {raw_zone} disagree")
    return f"Statcast raw zone {expected_raw}", str(index), str(expected_raw)


def _input_label(model_id: str, input_code: str) -> str:
    return _input_meta(model_id, input_code)["model"]


def _load_sources() -> tuple[list[dict], list[dict], dict[str, list[dict]], list[Path]]:
    metrics: list[dict] = []
    splits: list[dict] = []
    data: dict[str, list[dict]] = {}
    input_paths: list[Path] = []
    for player in PLAYER_ORDER:
        folder = PLAYER_SOURCE[player]
        run_path = folder / "run_manifest.json"
        run = json.loads(run_path.read_text(encoding="utf-8"))
        input_paths.append(run_path)
        if run.get("status") != "COMPLETED_EXPLORATORY_FOLLOWUP":
            raise ValueError(f"{player} report is not a completed follow-up: {run.get('status')}")
        if player == "Gerrit Cole":
            lock_path = folder / "selection_lock.json"
            lock = json.loads(lock_path.read_text(encoding="utf-8"))
            input_paths.append(lock_path)
            p_lock = lock["players"][0]
            if p_lock.get("prior_test_exposure_exclusion", {}).get("game_pk_count") != 39:
                raise ValueError("Cole corrected run is missing the 39-game prior-Test exclusion audit")

        for name in (
            "test_metrics.csv", "split_support.csv", "game_bootstrap_ci.csv",
            "per_class_metrics.csv", "confusion_matrices.csv", "paired_comparisons.csv",
            "feature_lineage.csv", "fit_log.csv", "training_loss.csv",
        ):
            path = folder / name
            if path not in input_paths:
                input_paths.append(path)
            data.setdefault(name, []).extend(row for row in read_csv(path) if row.get("player") == player)
        metrics.extend(row for row in data["test_metrics.csv"] if row["player"] == player)
        splits.extend(row for row in data["split_support.csv"] if row["player"] == player)
    return metrics, splits, data, input_paths


def _build_result_rows(metrics: list[dict], splits: list[dict], data: dict[str, list[dict]]) -> list[dict]:
    expected = {
        (player, *condition, target)
        for player in PLAYER_ORDER for condition in CONDITION_ORDER for target in TARGETS
    }
    observed = {(r["player"], r["model_id"], r["input_code"], r["target"]) for r in metrics}
    if observed != expected or len(metrics) != 42:
        raise ValueError(f"expected 42 unique player-condition-target rows; found {len(metrics)}")
    if len({(r["player"], r["model_id"], r["input_code"], r["target"]) for r in metrics}) != 42:
        raise ValueError("duplicate model/target metric row")

    split_lookup = {(r["player"], r["split"]): r for r in splits}
    lineages = {(r["player"], r["model_id"], r["input_code"], r["target"]): r
                for r in data["feature_lineage.csv"]}
    fits = {(r["player"], r["model_id"], r["input_code"], r["target"]): r
            for r in data["fit_log.csv"]}
    curves = {}
    for row in data["training_loss.csv"]:
        key = (row["player"], row["model_id"], row["input_code"], row["target"])
        curves[key] = max(curves.get(key, 0), int(row["epoch"]))

    output = []
    for row in metrics:
        key = (row["player"], row["model_id"], row["input_code"], row["target"])
        meta = _input_meta(row["model_id"], row["input_code"])
        lineage, fit = lineages[key], fits[key]
        if int(lineage["n_input_features"]) != meta["feature_count"]:
            raise ValueError(f"saved input count disagrees with readable schema for {key}")
        if lineage["fit_scope"] != "Train+Validation only":
            raise ValueError(f"unexpected fit scope for {key}: {lineage['fit_scope']}")
        player_splits = {split: split_lookup[(row["player"], split)] for split in ("train", "validation", "test")}
        test = player_splits["test"]
        if int(row["support"]) != int(test["pitches"]) or int(row["test_games"]) != int(test["games"]):
            raise ValueError(f"metric and split-support mismatch for {key}")
        output.append({
            "player": row["player"],
            "target": _target_name(row["target"]),
            "target_definition": TARGET_DEFINITIONS[row["target"]],
            "model": meta["model"],
            "algorithm": meta["algorithm"],
            "input_representation": meta["input"],
            "input_shape": meta["shape"],
            "input_feature_count": meta["feature_count"],
            "feature_count_semantics": meta["count_semantics"],
            "train_pitches": player_splits["train"]["pitches"],
            "train_games": player_splits["train"]["games"],
            "validation_pitches": player_splits["validation"]["pitches"],
            "validation_games": player_splits["validation"]["games"],
            "train_plus_validation_pitches": int(player_splits["train"]["pitches"]) + int(player_splits["validation"]["pitches"]),
            "train_plus_validation_games": int(player_splits["train"]["games"]) + int(player_splits["validation"]["games"]),
            "test_pitches": row["support"],
            "test_games": row["test_games"],
            "test_seasons": test["seasons"],
            "accuracy": row["accuracy"],
            "accuracy_ci_low": row["accuracy_ci_low"],
            "accuracy_ci_high": row["accuracy_ci_high"],
            "macro_f1": row["macro_f1"],
            "macro_f1_ci_low": row["macro_f1_ci_low"],
            "macro_f1_ci_high": row["macro_f1_ci_high"],
            "balanced_accuracy": row["balanced_accuracy"],
            "balanced_accuracy_ci_low": row["balanced_accuracy_ci_low"],
            "balanced_accuracy_ci_high": row["balanced_accuracy_ci_high"],
            "log_loss": row["log_loss"],
            "log_loss_ci_low": row["log_loss_ci_low"],
            "log_loss_ci_high": row["log_loss_ci_high"],
            "bootstrap_replicates": row["bootstrap_replicates"],
            "bootstrap_seed": row["bootstrap_seed"],
            "bootstrap_cluster": "game_pk",
            "fit_scope": lineage["fit_scope"],
            "fit_status": fit["status"],
            "fit_seconds": fit["fit_seconds"],
            "training_epochs": curves.get(key, 0),
            "fit_notes": fit["notes"],
            "inference_claim": row["inference_claim"],
        })
    player_order = {name: i for i, name in enumerate(PLAYER_ORDER)}
    condition_order = {key: i for i, key in enumerate(CONDITION_ORDER)}
    target_order = {TARGETS[key]: i for i, key in enumerate(TARGETS)}
    model_to_condition = {meta["model"]: key for key, meta in CONDITIONS.items()}
    output.sort(key=lambda r: (
        player_order[r["player"]], condition_order[model_to_condition[r["model"]]], target_order[r["target"]],
    ))
    return output


def _build_bootstrap_rows(rows: list[dict], saved_intervals: list[dict]) -> list[dict]:
    metric_sources = {"accuracy": "accuracy", "macro_f1": "macro_f1",
                      "balanced_accuracy": "balanced_accuracy", "log_loss": "log_loss"}
    intervals = {
        (r["player"], r["model_id"], r["input_code"], r["target"], r["metric"]): r
        for r in saved_intervals
    }
    if len(intervals) != 168:
        raise ValueError(f"expected 168 saved metric intervals; found {len(intervals)}")
    output = []
    for row in rows:
        condition = next(key for key, value in CONDITIONS.items() if value["model"] == row["model"])
        raw_target = next(key for key, label in TARGETS.items() if label == row["target"])
        for metric, label in METRIC_LABELS.items():
            source = intervals[(row["player"], condition[0], condition[1], raw_target,
                                metric_sources[metric])]
            low, high = _float(source["ci_low"]), _float(source["ci_high"])
            if abs(low - _float(row[f"{metric}_ci_low"])) > 1e-12 or abs(high - _float(row[f"{metric}_ci_high"])) > 1e-12:
                raise ValueError(f"saved Bootstrap interval sources disagree for {row['player']} {row['model']} {label}")
            if (int(source["replicates"]) != int(row["bootstrap_replicates"])
                    or int(source["seed"]) != int(row["bootstrap_seed"])
                    or source["cluster"] != "game_pk"):
                raise ValueError(f"unexpected Bootstrap settings for {row['player']} {row['model']} {label}")
            output.append({
                "player": row["player"], "target": row["target"], "model": row["model"],
                "algorithm": row["algorithm"], "input_representation": row["input_representation"],
                "metric": label, "estimate": row[metric],
                "ci_95_low": source["ci_low"], "ci_95_high": source["ci_high"],
                "test_pitches": row["test_pitches"], "test_games": row["test_games"],
                "replicates": source["replicates"], "seed": source["seed"],
                "resampling_unit": source["cluster"],
            })
    return output


def _build_per_class_rows(data: dict[str, list[dict]]) -> list[dict]:
    output = []
    for row in data["per_class_metrics.csv"]:
        label, class_id, raw_zone = _class_labels(row["target"], row["class_id"], row["raw_zone"])
        output.append({
            "player": row["player"], "target": _target_name(row["target"]),
            "model": _input_label(row["model_id"], row["input_code"]),
            "class_label": label, "class_id_zero_based": class_id, "raw_zone_id": raw_zone,
            "test_support": row["support"], "precision": row["precision"],
            "recall": row["recall"], "f1": row["f1"],
        })
    if len(output) != 315:
        raise ValueError(f"expected 315 per-class rows; found {len(output)}")
    return output


def _build_confusion_rows(data: dict[str, list[dict]]) -> list[dict]:
    output = []
    for row in data["confusion_matrices.csv"]:
        true_label, true_id, true_raw = _class_labels(row["target"], row["true_class_id"], row["true_raw_zone"])
        predicted_label, predicted_id, predicted_raw = _class_labels(
            row["target"], row["predicted_class_id"], row["predicted_raw_zone"]
        )
        output.append({
            "player": row["player"], "target": _target_name(row["target"]),
            "model": _input_label(row["model_id"], row["input_code"]),
            "true_class": true_label, "true_class_id_zero_based": true_id, "true_raw_zone_id": true_raw,
            "predicted_class": predicted_label, "predicted_class_id_zero_based": predicted_id,
            "predicted_raw_zone_id": predicted_raw, "count": row["count"],
        })
    if len(output) != 3633:
        raise ValueError(f"expected 3,633 confusion-matrix cells; found {len(output)}")
    matrix_totals: dict[tuple[str, str, str], int] = {}
    for row in output:
        key = (row["player"], row["target"], row["model"])
        matrix_totals[key] = matrix_totals.get(key, 0) + int(row["count"])
    result_lookup = {(r["player"], r["target"], r["model"]): int(r["test_pitches"]) for r in _CURRENT_RESULT_ROWS}
    if matrix_totals != result_lookup:
        raise ValueError("confusion-matrix totals do not match corresponding Test pitch counts")
    return output


def _build_paired_rows(data: dict[str, list[dict]]) -> list[dict]:
    output = []
    for row in data["paired_comparisons.csv"]:
        left, right = _input_label(row["left_model"], row["left_input"]), _input_label(row["right_model"], row["right_input"])
        output.append({
            "player": row["player"], "target": _target_name(row["target"]),
            "reference_model": left, "compared_model": right,
            "comparison": f"{right} minus {left} Macro F1",
            "macro_f1_difference_right_minus_left": row["delta_macro_f1_right_minus_left"],
            "paired_game_bootstrap_ci_95_low": row["bootstrap_ci_low"],
            "paired_game_bootstrap_ci_95_high": row["bootstrap_ci_high"],
            "bootstrap_fraction_difference_positive": row["bootstrap_fraction_positive"],
            "bootstrap_replicates": row["bootstrap_replicates"],
            "bootstrap_seed": row["bootstrap_seed"],
            "resampling_unit": "same game_pk clusters within player",
        })
    if len(output) != 18:
        raise ValueError(f"expected 18 saved paired comparisons; found {len(output)}")
    return output


def _build_training_loss_rows(data: dict[str, list[dict]]) -> list[dict]:
    output = []
    for row in data["training_loss.csv"]:
        meta = _input_meta(row["model_id"], row["input_code"])
        output.append({
            "player": row["player"], "target": _target_name(row["target"]),
            "model": meta["model"], "algorithm": meta["algorithm"],
            "input_shape": meta["shape"], "epoch": row["epoch"],
            "train_loss": row["train_loss"], "loss_partition": "Train",
            "validation_loss_recorded": "No", "test_loss_used_for_early_stopping": "No",
        })
    if len(output) != 480:
        raise ValueError(f"expected 480 saved training-loss points; found {len(output)}")
    return output


def _build_fit_rows(data: dict[str, list[dict]]) -> list[dict]:
    fits = {(r["player"], r["model_id"], r["input_code"], r["target"]): r for r in data["fit_log.csv"]}
    output = []
    for row in data["feature_lineage.csv"]:
        fit = fits[(row["player"], row["model_id"], row["input_code"], row["target"])]
        meta = _input_meta(row["model_id"], row["input_code"])
        output.append({
            "player": row["player"], "target": _target_name(row["target"]),
            "model": meta["model"], "algorithm": meta["algorithm"],
            "input_representation": meta["input"], "input_shape": meta["shape"],
            "input_feature_count": row["n_input_features"],
            "feature_count_semantics": meta["count_semantics"],
            "test_support": row["test_support"], "fit_scope": row["fit_scope"],
            "fit_status": fit["status"], "fit_seconds": fit["fit_seconds"], "fit_notes": fit["notes"],
        })
    if len(output) != 42:
        raise ValueError(f"expected 42 saved fit/lineage rows; found {len(output)}")
    return output


def _split_rows(splits: list[dict]) -> list[dict]:
    names = {"train": "Train", "validation": "Validation", "test": "Test"}
    return [{
        "player": row["player"], "split": names[row["split"]], "pitches": row["pitches"],
        "games": row["games"], "seasons": row["seasons"], "split_group": "game_pk",
    } for row in splits]


def _input_guide() -> list[dict]:
    return [{
        "model": CONDITIONS[key]["model"], "algorithm": CONDITIONS[key]["algorithm"],
        "input_representation": CONDITIONS[key]["input"], "one_pitch_input_shape": CONDITIONS[key]["shape"],
        "feature_count": CONDITIONS[key]["feature_count"],
        "feature_count_semantics": CONDITIONS[key]["count_semantics"],
        "sequence_length_cap_frames": 32 if "프레임" in CONDITIONS[key]["shape"] else "해당 없음",
        "input_target_timing": "투수 포즈 prefix는 PKH→FS; 경기 상황 입력은 투구 전 정보만" if key != ("B1", "NONE") else "모델 입력 없음; Train+Validation 클래스 비율만 사용",
        "preprocessing_fit_scope": "Train+Validation only",
        "output": "13개 위치 구역 확률 또는 안/밖 위치 확률 (target별 별도 모델)",
        "temporal_limit": "전체 클립으로 FS를 탐지한 뒤 prefix를 구성한 후향적 실험; 실시간 성능 주장 아님",
    } for key in CONDITION_ORDER]


def _table_row_source_map(rows: list[dict]) -> dict[tuple[str, str, str], dict]:
    return {(r["player"], r["target"], r["model"]): r for r in rows}


def _readme(rows: list[dict], splits: list[dict], per_class_count: int, confusion_count: int,
            paired_count: int, bootstrap_count: int, loss_count: int) -> str:
    lines = [
        "# Cole·Ohtani·Darvish RQ3 상세 비교 결과", "",
        "이 보고서는 이미 저장된 집계 결과와 학습·분할 진단 기록만 읽었습니다. 모델 재학습, 새 예측 생성, Test 정답 재접근, 지표 재계산은 수행하지 않았습니다. 표의 수치는 원본 저장 결과를 사람이 읽는 이름으로 옮겼습니다.", "",
        "## 빠르게 읽기", "",
        "- 선수별로 7개 모델 입력 조건 × 2개 예측 목표, 총 42개 결과를 보여줍니다.",
        "- Accuracy, Macro F1, Balanced Accuracy, Log Loss는 모두 경기 단위 Bootstrap 2,000회 95% 구간과 함께 표시했습니다. 구간은 경기(`game_pk`)를 재표집한 불확실성 요약입니다.",
        "- 한 투구는 하나의 `game_pk`에만 속하도록 Train, Validation, Test를 나눴습니다. 점수 비교는 선수 간 순위를 뜻하지 않습니다.",
        "- `FS` 이벤트는 전체 클립을 본 뒤 검출됩니다. 투구 입력은 `PKH→FS` prefix지만, 이 실험은 실시간 예측 평가가 아닙니다.", "",
        "## 실험 입력과 출력", "",
        "각 분석 표본은 한 투구의 키포인트 시퀀스와 투구 전 경기 상황입니다. 모든 시계열 모델에서 프레임 축과 채널 축을 그대로 보존해 TCN/GRU에 넣었습니다. 따라서 `32×87`은 87개 변수를 한 번에 펼친 벡터가 아니라 최대 32개 시점 각각의 87채널입니다. 직접 관절 각도 입력으로 기록된 조건은 없고, 조건에 따라 관절 좌표 또는 그로부터 만든 기하 표현을 사용합니다.", "",
        "| 모델 | 알고리즘 | 투구 한 개의 입력 | 입력 차원 해석 |", "|---|---|---|---|",
    ]
    for key in CONDITION_ORDER:
        meta = CONDITIONS[key]
        lines.append(f"| {meta['model']} | {meta['algorithm']} | {meta['input']} | {meta['shape']} |")
    lines += [
        "", "경기 상황 벡터는 공·스트라이크 수, 아웃 수, 이닝, 1·2·3루 점유, 홈·원정 및 공격·수비 점수, 타자 타석 방향, 투수 투구 손, 초·말 구분을 인코딩한 값입니다. 주자 ID는 사용하지 않고 해당 루의 점유 여부만 넣었습니다. 투구 결과·구종·zone·투구 후에 생기는 정보를 경기 상황 입력으로 넣지 않았습니다.",
        "", "기하 요약 벡터의 보존된 기록은 총 204개 포즈/기하 요약 특성과 22개 상황 특성입니다. 원래 저장된 `feature_lineage.csv`에는 전체 요약 특성명 목록이 없고 개수와 적합 범위만 기록되어 있습니다. 그러므로 이 보고서는 미보존된 채널명을 추정해 만들어내지 않습니다. 실제 저장된 입력 크기·적합 시간·적합 범위는 `three_pitcher_fit_lineage.csv`에서 확인할 수 있습니다.",
        "", "## 경기 단위 Train·Validation·Test 표본", "",
        "| 선수 | 분할 | 투구 수 | 경기 수 | 포함 시즌 |", "|---|---|---:|---:|---|",
    ]
    split_names = {"train": "Train", "validation": "Validation", "test": "Test"}
    for row in splits:
        lines.append(f"| {row['player']} | {split_names[row['split']]} | {row['pitches']} | {row['games']} | {row['seasons']} |")
    lines += [
        "", "Ohtani와 Darvish는 `rq3_external_group_split_v1` SHA-256 구간 분할을 사용했습니다. Cole은 과거 E7 Test 정답이 노출된 경기와 조기 파일럿 Test 경기를 합친 39경기를 새 코호트에서 제외한 뒤 `rq3_external_group_split_v2`를 적용했습니다. 모든 분할 잠금과 제외 목록은 아래 선수별 원본 보고서에서 확인할 수 있습니다.",
        "", "## 13개 위치 구역", "",
        "아래 점수의 `[낮음, 높음]`은 각 지표의 경기 단위 Bootstrap 95% 구간입니다. Macro F1은 고정된 13개 클래스 전체를 대상으로 하며 Test에 나오지 않은 클래스의 F1도 0으로 포함됩니다. 클래스별 세부 Recall/Precision/F1은 `three_pitcher_per_class_metrics.csv`에 있습니다.", "",
        _table([r for r in rows if r["target"] == TARGETS["zone_id"]]),
        "", "이 표에서 확인할 수 있는 것은 각 선수의 해당 Test 표본에서 산출한 관측 점수와 경기 재표집에 따른 변동 범위입니다. 클래스 불균형과 희소 zone이 Macro F1·Balanced Accuracy에 영향을 줍니다. 표본 경기 수가 제한적이므로 구간은 확정적인 성능 보장을 뜻하지 않습니다.",
        "", "## 스트라이크존 안/밖 위치", "",
        "안은 Statcast 원시 zone 1–9, 밖은 zone 11–14로 정의한 투구 위치 구분입니다. 심판의 스트라이크/볼 판정값이 아닙니다. Accuracy와 Macro F1이 다르면 다수 클래스 정답률과 두 클래스 간 균형이 다르게 나타난 것입니다.", "",
        _table([r for r in rows if r["target"] == TARGETS["outside"]]),
        "", "이 표는 각 선수의 Test 위치 구분 성능만 설명합니다. 이 결과로 스트라이크 판정 정확도, 선수의 능력 순위, 또는 다른 경기·시즌으로의 일반화가 입증되지는 않습니다.",
        "", "## 상세 분석 파일과 열 설명", "",
        "아래 CSV는 위 42개 결과를 세부 지표·클래스·행렬·재표집 수준으로 풀어 둔 집계 산출물입니다. 모든 표는 저장된 결과를 설명하는 용도이며 Test를 다시 평가한 출력이 아닙니다.", "",
        "| 파일 | 행 수 | 내용과 주요 열 |", "|---|---:|---|",
        f"| `three_pitcher_results.csv` | {len(rows)} | 선수·목표·모델·입력 정의, Train/Validation/Test 표본, Accuracy/Macro F1/Balanced Accuracy/Log Loss 및 각 95% 구간, 적합 시간·epoch·범위 |",
        f"| `three_pitcher_per_class_metrics.csv` | {per_class_count} | 클래스별 support, Precision, Recall, F1. zone 목표는 실제 Statcast raw zone 번호, 안/밖 목표는 사람이 읽는 클래스명 |",
        f"| `three_pitcher_confusion_matrices.csv` | {confusion_count} | 모델·선수·목표별 모든 true/predicted 클래스 셀과 투구 수. 0건인 셀도 포함 |",
        f"| `three_pitcher_game_bootstrap_ci.csv` | {bootstrap_count} | 네 지표별 점추정과 경기 단위 Bootstrap 95% 하한·상한, 반복 수·seed |",
        f"| `three_pitcher_paired_comparisons.csv` | {paired_count} | 같은 선수의 같은 게임 묶음에서 저장된 모델 쌍 차이, 오른쪽−기준 Macro F1 및 짝지은 Bootstrap 구간 |",
        f"| `three_pitcher_training_loss.csv` | {loss_count} | 딥러닝 조건의 epoch별 Train loss. Validation loss는 원본 기록에 없으며 Test 기반 조기 종료는 사용되지 않음 |",
        "| `three_pitcher_fit_lineage.csv` | 42 | 저장된 입력 차원, 적합 범위, 상태, 시간 및 진단 메모 |",
        "| `split_summary.csv` | 9 | 선수별 split 투구 수·경기 수·시즌, 분리 그룹 |",
        "| `model_input_guide.csv` | 7 | 사람이 읽는 입력, 배열 형태, 채널/특징 수, 시간적 한계, 출력 설명 |",
        "| `report_build_manifest.json` | 1 | 집계 입력·출력의 SHA-256, 행 수, 생성 시각 및 재학습/정답 접근 플래그 |", "",
        "`class_id_zero_based`는 내부 고정 인코딩을 추적하기 위한 열입니다. 13-zone에서 0부터 12까지는 `raw_zone_id` 1,2,3,4,5,6,7,8,9,11,12,13,14 순서이고, 안/밖은 0=안·1=밖입니다. 혼동행렬의 각 모델·목표 합계는 해당 Test 투구 수와 같습니다.",
        "", "### 지표 읽는 법", "",
        "- **Accuracy**: 전체 Test 투구 중 예측 클래스가 맞은 비율입니다.",
        "- **Macro F1**: 각 클래스를 같은 비중으로 평균한 F1입니다. 희소·미출현 zone의 성능 저하가 반영됩니다.",
        "- **Balanced Accuracy**: 클래스별 Recall의 평균입니다.",
        "- **Log Loss**: 정답 클래스 확률에 대한 로그 손실입니다. 작을수록 확률 예측의 정답 할당이 낫습니다. 확신이 강한 오답은 큰 손실을 냅니다.",
        "- **경기 Bootstrap 95% 구간**: 투구 단위가 아니라 Test 경기를 군집 단위로 재표집한 구간입니다. 구간을 모델 간 차이 검정으로 해석하지 마세요.",
        "- **짝지은 비교**: 같은 선수 내에서 저장된 비교 쌍을 같은 경기 묶음으로 비교합니다. 선수 사이의 비교가 아니며, 유의성 선언이나 Test 기반 모델 선택을 뜻하지 않습니다.",
        "- **학습 곡선**: 저장된 Train loss만 제공합니다. 원본에 Validation loss 시계열이 없어 그 값을 보충하거나 추정하지 않았습니다.",
        "", "## 해석 한계와 보존된 실패 이력", "",
        "- Ohtani/Darvish 공식 자료의 zone 분포 범위를 split lock 이전에 살펴본 이력이 있어 전체 결과는 탐색적입니다.",
        "- Cole의 원본 전처리 매니페스트는 사람 최종 검토 완료 표본이 없었습니다. 임시 입력 상태를 정규화해 기존 전처리 함수를 사용했으며, 이는 사람의 품질 승인이 아닙니다. 상세 전처리 및 39경기 제외 기록은 Cole 보고서를 참조하세요.",
        "- Cole의 첫 파일럿은 기존 E7 Test 노출 투구가 개발 분할과 파일럿 Test에 포함된 사실이 확인되어 최종 비교에서 제외했고 감사 기록을 보존했습니다. 여기에는 수정 분할의 결과만 들어 있습니다.",
        "- 점수·Bootstrap 구간은 결과를 본 뒤 모델 선택, feature 변경, 재평가에 사용하지 않았습니다. Test에서 선택되지 않은 조건에 실패 점수나 0점을 부여하지 않았습니다.",
        "- 세 선수의 데이터 선별 이력, Test 크기, 경기 수, 시즌이 서로 다르므로 점수 차이를 투수 능력 비교로 읽으면 안 됩니다.",
        "", "## 세부 감사 원본", "",
        "- [Cole 수정 후속 실험](../cole_followup/README.md): 수정 분할, 소스 매핑, 입력/적합 기록, 예측 저장 후 target 접근 이력.",
        "- [Cole 제외 파일럿 감사](../cole_followup_pilot_superseded/README.md): 독립성 오류와 최종 비교에서 제외한 이유.",
        "- [Ohtani/Darvish 후속 실험](../multi_pitcher_followup/README.md): 원래 상세 결과 및 감사 산출물.",
        "- 이 보고서의 생성 명령: `python analysis/rq3_modeling/scripts/build_three_pitcher_comparison.py`.",
    ]
    return "\n".join(lines) + "\n"


_CURRENT_RESULT_ROWS: list[dict] = []


def main() -> None:
    global _CURRENT_RESULT_ROWS
    metric_rows, split_source, source_data, source_paths = _load_sources()
    result_rows = _build_result_rows(metric_rows, split_source, source_data)
    _CURRENT_RESULT_ROWS = result_rows
    split_rows = _split_rows(split_source)
    per_class_rows = _build_per_class_rows(source_data)
    confusion_rows = _build_confusion_rows(source_data)
    paired_rows = _build_paired_rows(source_data)
    bootstrap_rows = _build_bootstrap_rows(result_rows, source_data["game_bootstrap_ci.csv"])
    training_loss_rows = _build_training_loss_rows(source_data)
    fit_rows = _build_fit_rows(source_data)
    guide_rows = _input_guide()

    OUTPUT.mkdir(parents=True, exist_ok=True)
    outputs = {
        "three_pitcher_results.csv": result_rows,
        "three_pitcher_per_class_metrics.csv": per_class_rows,
        "three_pitcher_confusion_matrices.csv": confusion_rows,
        "three_pitcher_game_bootstrap_ci.csv": bootstrap_rows,
        "three_pitcher_paired_comparisons.csv": paired_rows,
        "three_pitcher_training_loss.csv": training_loss_rows,
        "three_pitcher_fit_lineage.csv": fit_rows,
        "split_summary.csv": split_rows,
        "model_input_guide.csv": guide_rows,
    }
    for filename, rows in outputs.items():
        write_csv(OUTPUT / filename, rows)

    readme = _readme(result_rows, split_source, len(per_class_rows), len(confusion_rows), len(paired_rows),
                     len(bootstrap_rows), len(training_loss_rows))
    (OUTPUT / "README.md").write_text(readme, encoding="utf-8")

    manifest = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "human-readable aggregation of already persisted three-pitcher RQ3 follow-up outputs",
        "builder_script": {"path": Path(__file__).resolve().relative_to(RQ3).as_posix(),
                           "sha256": _sha256(Path(__file__).resolve())},
        "models_refit": False,
        "predictions_generated": False,
        "test_labels_read": False,
        "test_scores_recalculated": False,
        "input_files": [
            {"path": path.relative_to(RQ3).as_posix(), "sha256": _sha256(path),
             "rows": (len(read_csv(path)) if path.suffix.lower() == ".csv" else None)}
            for path in sorted(set(source_paths))
        ],
        "output_files": [
            {"path": name, "sha256": _sha256(OUTPUT / name), "rows": len(rows)}
            for name, rows in outputs.items()
        ] + [{"path": "README.md", "sha256": _sha256(OUTPUT / "README.md"), "rows": None}],
    }
    (OUTPUT / "report_build_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"output_directory": str(OUTPUT), "result_rows": len(result_rows),
                      "detail_rows": {name: len(rows) for name, rows in outputs.items()}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
