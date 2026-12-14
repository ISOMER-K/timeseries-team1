# RQ3 저장 결과 검토 노트

작성일: 2026-11-10
범위: 저장된 E0–E8 집계 결과 검토. 이 노트와 `notebooks/09_result_review.ipynb`는 모델을 학습·재학습·예측하지 않으며 원 target 행을 다시 읽지 않습니다.

## 확인된 사실

- Registry에는 29개 모델 종류가 기록돼 있습니다. E6 frozen 파일에는 `stage + model_id + input_code + target`로 식별되는 22개 조건이 있습니다. E6 selection은 E1–E5 Validation을 확인한 뒤 이뤄진 posthoc 선택이며, selection rules에는 preregistered numeric threshold가 없습니다. E1–E5 Validation metrics는 총 198행이고 각 cohort ID를 보존했습니다. E1/E2의 `all_pitches`, `fs_eligible`, `fs_prefix_common` cohort는 같은 표본이 아닙니다.
- Validation 공통 FS-prefix는 211투구/10경기, E7 `fs_prefix_321` Test는 321투구/13경기입니다. E7 recovery의 26행은 `fs_prefix_321` cohort 조건 22개와 `full_test_333` Baseline 문맥 조건 4개입니다. 전체 333 pitch의 Baseline 문맥 행은 공통 321 pitch Test 표와 분리했습니다.
- E1 exclusion aggregate에는 Train 28건, Validation 38건이 기록돼 있고 사유는 source PKH 또는 detected FS 누락으로 duration-only 및 C+duration을 만들 수 없는 경우입니다. Prefix QC의 FS-ready 수는 Train 1,012, Validation 211, Test 321이며, Test 12건은 집계 QC의 `fs_missing`입니다. 다른 event/prefix 부족 이유는 audit에서 기록되지 않았습니다.
- E7 `fs_prefix_321`(321투구/13경기) 13-zone에서 B2/C는 Macro F1 0.075097, Accuracy 0.348910, Log Loss 2.131379입니다. T05/C+U+T_geometry는 Macro F1 0.094914이지만 Accuracy 0.112150, Log Loss 14.393007입니다. 저장 confusion matrix의 B2 예측은 raw zone 11에 160회, raw zone 14에 158회 집중됩니다.
- E7 `fs_prefix_321`(321투구/13경기) `outside`에서 B2/C는 Macro F1 0.518660, Accuracy 0.666667, Log Loss 0.621852입니다. T13/C+U+T_geometry는 Macro F1 0.592771, Accuracy 0.607477, Log Loss 0.650250입니다. T13의 Macro F1 증가는 Accuracy와 확률 점수가 동시에 좋아졌다는 뜻이 아닙니다.
- 저장된 paired table의 P06 `zone_id` 비교(Q06 TCN, D_matched→R_time)는 ΔMacro F1 +0.028101, 경기 bootstrap 95% 구간 [+0.005457, +0.052146]입니다. 이 구간은 Validation을 확인한 뒤 동결한 여섯 비교 중 하나로, 사후 선택·탐색 목적이며 다중비교 보정이 없습니다.
- 원래 E7은 P05/zone_id pair assembly가 첫 D+ 후보인 Q04/D+를 선택해 동결된 Q06/D 대 Q06/D+와 결합하지 못하면서 실패했습니다. 원 실패 amendment는 그대로 남아 `rescore_permitted=false`입니다. 별도 authorization 아래 기존 저장 예측으로 완료된 E7 recovery는 별도 기술 복구이며 독립 평가가 아닙니다. recovery audit은 refit 및 새 예측이 없었다고 기록합니다.

## 시사점

13-zone에서는 Macro F1 하나로 전반적인 개선을 말하기 어렵습니다. T05의 더 높은 Macro F1은 훨씬 낮은 Accuracy와 매우 큰 Log Loss를 동반합니다. B2는 raw zone 11/14 중심 예측으로 Accuracy가 상대적으로 높아도 여러 zone을 고르게 찾지 못합니다. `outside`에서도 T13의 Macro F1은 높지만 Accuracy는 낮고 Log Loss는 높습니다.

현재 결과는 강한 pitch-location 예측 성능의 근거보다, 제한된 한 투수 자료에서 입력 표현과 시간 보존의 영향이 일관적인지 탐색한 결과로 읽는 편이 맞습니다. E7 점수는 기술 복구의 저장 집계이며, 새로운 독립 재현으로 해석할 수 없습니다.

## 입증하지 못한 주장

- 모든 투구 동작과 위치 사이에 관계가 없다는 주장.
- LSTM 또는 Transformer가 다른 설정이나 새 데이터에서도 정보를 찾을 수 없다는 주장. 특히 Q08/D·D+의 `zone_id` Test 값과 Q10 Test 값은 동결되지 않아 `—`/미동결·미평가입니다. 실패나 0점이 아닙니다.
- DTW가 언제나 해롭거나 원 시간축이 항상 더 유리하다는 주장.
- Cole 외 투수, 새 경기, 다른 구종 또는 카메라에 일반화된다는 주장.
- B2와 T13의 차이가 통계적으로 우월하다는 주장. 이를 위한 paired Test bootstrap은 저장 결과에 없으며 새로 계산하지 않았습니다.

## 한계와 해석 조건

- E6 selection은 E1–E5 Validation을 살핀 뒤 이뤄진 posthoc 선택이며 preregistered numeric threshold가 없었습니다. 따라서 paired intervals는 선택 편향을 포함할 수 있습니다.
- P05/P06/P07의 여섯 Test interval은 경기 단위 95% 기술 구간이며, 다중비교 보정이나 confirmatory inference가 아닙니다.
- Validation 211/10과 Test 321/13은 경기와 투구가 다른 코호트입니다. scatter는 같은 동결 조건의 저장 점수를 나란히 놓을 뿐 같은 표본에서의 직접 비교가 아닙니다.
- 네 개 full-Test Baseline 행의 333/13 cohort는 FS-prefix 모델 조건의 321/13 cohort와 섞지 않았습니다.
- FS cutoff는 탐지 조건을 포함한 회고적 분석입니다. 실제 온라인 예측 가능성을 입증하지 않습니다.

## 후속 연구

새 투수·구종·경기에서 평가 조건과 비교 대상을 결과 확인 전에 고정하고 독립적으로 재현해야 합니다. 새 분석 전에 paired uncertainty와 다중비교 처리, baseline 비교법을 계획해야 합니다. 실시간 주장은 미래 영상 정보를 참조하는 FS 검출 의존성을 제거하거나 별도 실시간 검출기로 검증한 후에만 다뤄야 합니다.

## 출처와 검증 경계

Notebook은 저장된 registry, E1/E2 `metrics.csv`, E3–E5 metrics 및 training-loss CSV, split support/QC/exclusion aggregates, E6 rankings/frozen/seed/pair-game reports, E7 recovery metrics/confusion/paired/audit, E7 failure amendment, E8 status/summary, `reports/coverage_report.md`, `reports/data_audit.json`, `src/targets.py`의 class order를 사용합니다. Test label row, manifest, prediction-row 파일은 Notebook에서 읽지 않았습니다. 저장 confusion matrices에서 Accuracy와 per-class Recall을 재계산한 부분은 무결성 확인으로만 사용했습니다.

Fresh Python 3.12.13 `cv` kernel에서 26/26 code cell 실행이 완료됐습니다. Notebook은 73 cells(47 Markdown, 26 code), 16 inline HTML tables, 13 inline figures를 포함합니다. Composite identity 중복 검사, 22개 Validation-to-Test frozen join, 26개 confusion-matrix integrity checks, E6 pair-game identity 중복 검사가 통과했습니다.
