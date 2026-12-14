# Gerrit Cole — 수정 RQ3 후속 실험

## 결과

기존 Ohtani/Darvish 비교와 같은 7개 모델 입력 조건, 두 예측 목표를 적용했습니다. Train+Validation에서 적합한 뒤 게임이 분리된 Test에 한 번 예측해 **14개 모델×목표 점수**를 저장했습니다. 세 선수의 읽기 쉬운 전체 결과 표는 [비교 보고서](../three_pitcher_comparison/README.md)에서 확인할 수 있습니다.

| 분할 | 투구 | 경기 | 시즌 |
|---|---:|---:|---|
| Train | 1,662 | 85 | 2018–2023 |
| Validation | 423 | 25 | 2018–2023 |
| Test | 382 | 21 | 2018–2023 |

모든 표본을 `game_pk` 기준으로 분리했습니다. 이번 Cole 분할은 과거 Test 정답 노출 경기를 먼저 제외해야 해서 SHA-256 해시 접두어 `rq3_external_group_split_v2`로 Train 70% 미만, Validation 70–84, Test 85–99 구간을 배정했습니다. Test는 21경기이며, Ohtani/Darvish보다 Test 투구 수가 다르므로 성능 차이를 선수 간 능력 순위로 해석하지 않습니다.

## 독립성 감사

Cole의 과거 E7 Test에는 333개 고유 투구 ID와 13개 경기가 기록돼 있습니다. 첫 파일럿 실행은 그 중 103개를 Train, 78개를 Validation에 포함했고 114개를 파일럿 Test에서 다시 포함했습니다. 따라서 파일럿은 최종 비교에서 제외하고 [감사용 폴더](../cole_followup_pilot_superseded/README.md)에 보존했습니다.

수정 실행은 과거 E7 Test 정답이 노출된 경기 13개와 파일럿 Test 정답을 열었던 경기 31개의 합집합인 **39경기**를 새 분할 전에 코호트에서 제거했습니다. 수정 코호트와 두 선행 Test ID 집합의 교집합은 각각 0개였습니다. 파일럿 결과 및 기존 E7 예측·잠금·복구 기록은 이 보고서를 만들기 위해 변경하지 않았습니다.

Test 예측과 확률은 `test_predictions_target_free.csv`에 먼저 저장한 뒤에만 Test zone 정답을 읽었습니다. `test_access_audit.csv`는 이 접근 순서와 382개 투구/21경기를 기록합니다. 점수를 본 뒤 모델·입력·하이퍼파라미터를 바꾸거나 예측을 다시 만들지 않았습니다.

## 데이터와 전처리 제한

Cole 원본 매니페스트의 5,979개 행은 `needs_review`, 152개 행은 `failed`였고, 사람의 최종 검토가 완료된 표본은 없었습니다. 원본은 수정하지 않았습니다. 전처리 실행을 위해 격리된 임시 매니페스트에서 키포인트가 있는 행의 처리 상태를 `success`로, 키포인트가 없는 행은 `failed`로 정규화했습니다. 비어 있는 투구 손 값은 같은 행의 `p_throws=R`에서만 채웠습니다. 이 임시 상태 표시는 사람의 품질 승인을 의미하지 않습니다.

기존 triage의 percentile 기준에 사용할 사전 승인 `success` 코호트가 없어서, 키포인트가 존재하는 5,963개 행을 기준 분포로 삼고 기존 `exclude_flags`/`suspect_flags` 규칙으로 triage를 계산했습니다. 이어 기존 화면 품질, 동작 이벤트, 경기별 구도, `keep`, FPS, PKH→FS 순서, 5–32 프레임 prefix 조건을 적용했습니다. 이 자동 선별은 Ohtani/Darvish의 저장된 선행 S1 판정과 완전히 동일한 리뷰 이력을 갖지 않습니다. 선수별 표본 선별 차이는 비교 해석의 한계입니다.

| 사전 선별 항목 | 투구 수 |
|---|---:|
| 원본 후보 | 6,131 |
| 전처리 `keep` 제외 | 962 |
| 원본 영상 45fps 이하 | 1,383 |
| 과거 Test 접근 경기 제외 | 905 |
| 유효하지 않은 PKH→FS 이벤트 | 408 |
| 5–32 프레임 밖 prefix | 4 |
| 공식 Statcast 정확한 투구 일치 없음 | 2 |
| 최종 실험 코호트 | 2,467 |

최종 코호트의 2,467개 투구는 Test 정답 접근 전에 잠겼고, DTW 템플릿·스케일러·결측 처리·클래스 가중치·모델 적합은 Train+Validation에만 적용했습니다. Test의 클래스 지지 수는 모델 조건을 정하거나 하이퍼파라미터를 바꾸는 데 쓰지 않았습니다.

## 정답 자료와 재현 감사

Statcast의 Gerrit Cole 투구(MLBAM 543037, 2013–2023 FF/SI)와 catalog 투구를 경기 ID, 타석 번호, 투구 번호, 투수 ID, 구종, 날짜로 대조했습니다. 정답 값이 아닌 식별 필드만 먼저 읽어 6,131개 중 6,129개를 공식 CSV 행과 고유하게 연결했고, 2개는 정확한 일치 행이 없어 제외했습니다. [rq3_cole_source_line_map.csv](rq3_cole_source_line_map.csv)는 `pitch_uid`와 CSV 행 번호만 보유합니다. 공식 CSV는 저장소에 복사하지 않았습니다.

- 입력 원본 CSV SHA-256: `3d2dc9ba2459689fe6eeffa98431564173c1590ae40d9eadaf5962bafd5da15a`
- 원본: [Baseball Savant Statcast Search](https://baseballsavant.mlb.com/statcast_search)
- 분할/입력 해시/39개 제외 경기: [selection_lock.json](selection_lock.json), [prior_test_exposed_games.csv](prior_test_exposed_games.csv)
- 실제 적용한 선별 및 이벤트 산출물은 압축 보존: [s1_selection.csv.gz](s1_selection.csv.gz), [s3_events.csv.gz](s3_events.csv.gz). 압축을 풀었을 때 SHA-256은 잠금의 `input_hashes`와 일치합니다.
- 모델별 점수와 게임 Bootstrap: `test_metrics.csv`, `game_bootstrap_ci.csv`, `paired_comparisons.csv`
- 혼동행렬·클래스 Recall: `confusion_matrices.csv`, `per_class_metrics.csv`
- 적합 범위·학습 곡선·예측: `feature_lineage.csv`, `fit_log.csv`, `training_loss.csv`, `test_predictions_target_free.csv`
- Test 접근 순서 및 실행 상태: `test_access_audit.csv`, `run_manifest.json`

## 해석

Cole의 수정 Test에서는 13개 위치 구역의 Macro F1이 모든 조건에서 낮았습니다. 가장 큰 기술적 점수는 DTW 정렬 기하 시계열 TCN의 0.094였고, 안/밖 목표에서는 DTW 정렬 기하·시간 시계열 TCN이 0.525였습니다. 두 값 모두 21경기 Test의 탐색적 결과이며 승자 선택 근거로 사용하지 않았습니다. 높은 Log Loss와 넓은 Bootstrap 구간도 원래 측정값 그대로 남겼습니다.

PKH/FS는 전체 클립을 사용한 후향적 자동 이벤트 검출입니다. 따라서 이 실험은 실시간 투구 예측이나 이벤트 감지 성능을 입증하지 않습니다.
