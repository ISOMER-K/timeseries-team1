# RQ3 split v1 — Gerrit Cole FF 2022–2023

상태: **사용자 확정 — 2026-11-08 (KST)**. Train 43경기 / validation 10경기 / test 13경기 배정과 아래 `game_pk` 목록을 최종 확정했다. 이 split은 `kdh` 설계의 평가 목적(같은 투수의 새 경기)을 따른다. 실제 모델 feature matrix가 아니라, 각 투구의 split 배정과 정답 라벨을 담은 manifest다.

## 적용 조건과 점검 결과

1. **코호트:** `features_scalar.csv`에서 Gerrit Cole FF, 2022–2023만 선택. feature 행 1,622개, `pitch_uid` 1,622개 고유.
2. **라벨 조인:** `labels_context.csv`에 `pitch_uid`로 1:1 조인. 1,622행 모두 `field_status=observed`, `game_pk`와 feature의 `game_id` 일치.
3. **라벨 보존:** 원본 `zone_source_raw`는 1–9, 11–14 그대로 저장. 잘못된/누락 라벨과 raw zone 10은 이 코호트에 없음. 기존 analysis `zone_id`(0–12)는 보조 컬럼으로만 보존.
4. **독립 단위:** 새 경기 일반화를 평가하므로 `game_pk` 전체를 한 split에 배정. 같은 game이나 pitch가 세트 사이에 나뉘지 않음.
5. **분할 크기:** 43/10/13 games (train/validation/test). 시즌은 train 22+21, validation 5+5, test 6+7 (2022+2023).
6. **Zone 층화:** game assignment 후보는 season별 고정 game quota를 유지하며 13개 raw zone의 pitch 수와 그 zone이 관측된 game 수를 전체 분포에 가깝게 맞춤. 세 split 모두 13개 raw zone 지원이 0보다 큼.
7. **데이터 주도 배정:** seed `20261108`로 120,000개 game-group 배정을 비교. 비용은 relative squared deviation의 가중 평균: zone별 pitch support 0.55, zone별 game support 0.35, split 총 pitch 수 0.10. feature–zone 관계나 모델 점수는 배정에 사용하지 않음.
8. **카메라/QC:** 이 입력에서는 모든 `camera_view=unknown`, `pose_quality_status=valid`이므로 추가 층화에 쓸 변이가 없음. unknown은 그대로 남김.
9. **코호트 범위:** `labels_context.csv`에는 같은 FF·시즌 구간 라벨이 1,730개 있어 feature cohort와 108개 차이가 남는다. 확정된 split v1은 모델 feature와 라벨이 모두 있는 1,622 pitch를 대상으로 하며, 이후 누락 feature가 복구되더라도 이 manifest의 배정은 바꾸지 않고 필요하면 새 split 버전을 만든다.

## Split 요약

| Split | Games | Pitches | 2022 games | 2023 games |
|---|---:|---:|---:|---:|
| Train | 43 | 1,040 | 22 | 21 |
| Validation | 10 | 249 | 5 | 5 |
| Test | 13 | 333 | 6 | 7 |
| **Total** | **66** | **1,622** | **33** | **33** |

## 배정된 game_pk

**Train (43):** 661057, 661162, 661222, 661256, 661262, 661271, 661283, 661287, 661317, 661318, 661328, 661333, 661344, 661697, 661737, 661893, 662010, 662148, 662342, 663160, 663233, 663410, 716413, 716646, 716781, 716943, 717011, 717160, 717237, 717304, 717378, 717447, 717684, 717905, 717995, 718058, 718210, 718339, 718397, 718476, 718557, 718626, 718781

**Validation (10):** 661235, 661258, 661933, 662797, 662896, 716492, 716854, 717766, 718271, 718699

**Test (13):** 661240, 661293, 661302, 661313, 661491, 662964, 716579, 716711, 717088, 717524, 717622, 717841, 718134

## Zone support

`zone_support_v1.csv`에 raw zone별 pitch 수와 포함 game 수를 저장했다. raw zone별 표본은 test에서 희소할 수 있으므로 성능표에는 support를 같이 보고한다.

| raw zone | Train pitches / games | Validation pitches / games | Test pitches / games |
|---:|---:|---:|---:|
| 1 | 21 / 17 | 6 / 4 | 8 / 6 |
| 2 | 21 / 15 | 6 / 4 | 7 / 5 |
| 3 | 32 / 25 | 8 / 4 | 11 / 8 |
| 4 | 26 / 19 | 6 / 6 | 10 / 6 |
| 5 | 41 / 29 | 11 / 6 | 13 / 8 |
| 6 | 69 / 33 | 13 / 7 | 18 / 11 |
| 7 | 46 / 25 | 10 / 6 | 12 / 8 |
| 8 | 51 / 31 | 12 / 7 | 20 / 10 |
| 9 | 76 / 37 | 18 / 7 | 25 / 10 |
| 11 | 230 / 41 | 57 / 10 | 76 / 12 |
| 12 | 126 / 36 | 34 / 8 | 35 / 12 |
| 13 | 87 / 32 | 18 / 7 | 29 / 10 |
| 14 | 214 / 41 | 50 / 10 | 69 / 12 |

## 산출물 해석

- `split_manifest_v1.csv`: 1행=1투구 전체 배정표.
- `train_manifest_v1.csv`, `validation_manifest_v1.csv`, `test_manifest_v1.csv`: 같은 manifest를 split별로 나눈 표. 모두 `pitch_uid`로 원 feature table과 연결한다.
- `game_assignment_v1.csv`: 1행=1경기, 원본 zone별 pitch count 포함.
- `zone_support_v1.csv`: split별 원본 zone support 요약.

이 파일들은 **membership/label manifest**이지, 바로 모델에 넣을 X matrix가 아니다. 실제 train/validation/test feature CSV는 cutoff와 S/U/T/Q feature allowlist를 정한 뒤 각각 만들며, `zone_source_raw`, `zone_id`, ID, post-release 값은 pre-release 입력에서 분리한다.

## 입력 파일 SHA-256

- `features_scalar.csv`: `d0488b704f3eeeefb6bc1c35fc03d786fc41f6ecacd49580d8a79a5c5ec8513e`
- `labels_context.csv`: `245e800b18631cd3437a1f59f38279a4e498595a2870d6734594291e97328df7`
- `s1_selection.csv`: `3640b9783c0970d3d1eb8cf23490231eaddf8582e206adbdd34e436de91b0fd5`
