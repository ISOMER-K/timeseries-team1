# D01. 카메라 보정: 경기 단위 affine (방식 S) 적용 — `A` = 보정 좌표, `A_uncal` 함께 저장

| 항목 | 내용 |
|---|---|
| decision_id | D01 |
| 상태 | 결정 (팀 계획: 설계 문서 기본값 "보정 좌표 `A` 를 주 후보"). **split-half 검증 기준은 통과하지 못함 — 보고 시 반드시 함께 밝힐 것** |
| 결정자·날짜 | 팀 계획에 따라 준호(전처리 담당) 적용, 2026-11-07. 검증은 2026-10 예전 파이프라인 + 2026-11-07 v2 데이터로 다시 수행 |
| 영향 | RQ1 game 간 비교, RQ2·RQ3 의 모든 pose 입력. 산출물 `pose.npz` 의 `A`, 모든 좌표 feature, DBA template |

## 질문과 적용 범위

game 마다 중계 카메라의 위치·줌·기울기가 다르다. 투구별 원점(PKH 골반)·고정 scale(준비 자세 torso) 위에 **game 단위 affine 보정**을 더하면
camera 차이를 줄이면서 투구별 동작 차이는 남길 수 있는가? 팀은 보정 좌표 `A` 를 주 입력으로 쓰기로 계획했고, 이 프로젝트는 그 계획대로 보정을 적용한다.

## 후보

| 후보 | 보정 기준(anchor) | 변환 |
|---|---|---|
| `none` | — | 보정 안 함 |
| **`S` (채택)** | 준비 자세 12관절 평균 위치 | 일반 2D affine (x, y 모두) |
| `SH` | 준비 자세 | 가로 방향만 (x' = a·x + b·y + c, y' = y) |
| `M` | 준비 자세 + PKH + BR* (36점) | 일반 2D affine |
| `MH` | 준비 자세 + PKH + BR* | 가로 방향만 |

game 평균 자세는 다리 들기 400 ms 기준 quick/slow 두 무리의 평균을 같은 비중으로 합쳐 만든다 (투구 style 구성 차이가 game 평균을 흔들지 않게).
template = 분석 세트별 game 평균들의 평균. 변환은 특이값 0.6~1.6, 비등방성 ≤ 1.6 일 때만 적용한다 (그 밖이면 그 game 은 보정 안 함).
적용 단위 = (분석 세트, `game_pk`). 준비 자세 투구가 5개 미만인 game 도 보정하지 않는다.

## S 를 고른 이유

- 설계 문서가 "`none` 과 **stance 기반 보정**을 먼저 비교하고, 동작 시점 anchor 는 추가 후보"로 정했다.
- M·MH 는 BR* 시점을 anchor 로 쓴다 → (1) RQ3 의 FS cutoff 입력에 BR* 이후 정보가 섞이고, (2) game 간 **실제 동작 차이까지 지울 수 있다** (설계 문서가 경계).
- SH 는 S 보다 모든 지표가 나쁘지는 않지만, 세로 방향 카메라 차이(기울기·줌)를 다루지 못한다.

## 적용 결과 (`s3_game_calibration.csv`, `s3_log.txt`)

| | 값 |
|---|---|
| 보정한 group | 204 / 226 (main FF 62/66, 2016–17 30fps 44/53, 60fps 전체 97/106, other 1/1) |
| 보정한 투구 | 4,591 / 5,043 (나머지 452 투구는 `A` = `A_uncal`, `affine_applied = False`) |
| 보정 안 한 22 group | 모두 비등방성 > 1.6 (그중 11개는 특이값도 범위 밖) |
| 적용된 변환 | 특이값 0.63–1.29, 비등방성 중앙값 1.21 · 최대 1.57, determinant 0.63–1.22 (뒤집힘 없음) |

## 검증: split-half (사전에 정한 기준)

- game 마다 투구를 무작위로 반씩 나눠 한쪽(fit)으로 변환을 구하고 다른 쪽(eval)에서 평가 (seed 0).
- 평가 지점: stance, PKH, FS, PKH–BR* 중간(mid), BR*, PKH→BR* 골반 가로 이동. `between` = game 평균 자세들의 퍼짐 (torso 단위), `within` = game 안 투구 간 퍼짐.
- 기준 (셋 다 만족해야 "검증 통과"): 전체 지점 평균 between 감소 > 5%, 가장 나빠진 지점도 −15% 이상, within 변화 ≤ 10%.

**v2 데이터 (`game_pk`, 2026-11-07) 결과** — `s3_validation.csv`, `s3_method_score.json`. 분석 세트 3개 평균, 양수 = between 커짐:

| 방식 | 보정에 안 쓴 시점(FS, mid, 골반 이동) | 전체 지점 평균 | 가장 나빠진 지점 | within 최대 변화 | 기준 |
|---|---:|---:|---:|---:|---|
| **S (적용)** | **+45%** | +47% | +156% | 3.0% | 미달 |
| SH | +29% | +27% | +56% | 4.4% | 미달 |
| M | −9% | −2% | +43% | 4.4% | 미달 |
| MH | −7% | −1% | +36% | 4.6% | 미달 |

main_FF_2022_23 의 between (torso 단위, eval 절반):

| 시점 | none | S | SH | M | MH |
|---|---|---|---|---|---|
| stance | 0.082 | 0.091 | 0.094 | 0.086 | 0.088 |
| PKH | 0.046 | 0.119 | 0.072 | 0.060 | 0.057 |
| FS | 0.103 | 0.143 | 0.110 | 0.084 | 0.092 |
| mid | 0.062 | 0.122 | 0.091 | 0.062 | 0.068 |
| BR* | 0.090 | 0.151 | 0.108 | 0.068 | 0.076 |
| 골반 이동 | 0.060 | 0.088 | 0.088 | 0.053 | 0.053 |

예전 파이프라인(날짜 grouping, 2026-10)의 같은 검증도 S +45%, 네 방식 모두 미달로 같은 결론이었다 (표: `docs/affine_validation_stats.md`).

## 해석 — 왜 보정이 경기 간 차이를 키우나

- game 평균 stance 의 차이에는 camera 외의 차이(투구 style, 실제 자세 변화, 추정 잡음)가 섞여 있다. 그 차이를 "카메라"로 보고 맞추면 다른 시점이 틀어진다.
- 준비 자세는 관절이 몸 중심선 근처에 몰려 있어 affine 6개 값을 정하기에 정보가 약하다 (작은 잡음에도 회전·기울기가 크게 흔들림).
- 2D affine 으로는 3D 시점 차이를 복원할 수 없다.
- within 은 거의 변하지 않았다 (3%) → 보정이 투구별 차이를 지우지는 않는다.

## 이 결정과 함께 지킬 것

1. **보고서 표현:** "camera 차이를 제거했다" (X) → "경기 단위 affine(준비 자세 기준)을 적용했으나 split-half 검증에서 보정에 쓰지 않은 시점의 경기 간 차이가 줄지 않았다(+45%). 경기 단위 분석 설계로 함께 통제했다" (O).
2. **민감도 분석:** RQ1 의 game 간 결론은 보정 전 좌표(`A_uncal`, `pose.npz` 에 같이 저장)로도 같은지 확인한다. feature 전체를 보정 전 좌표로 다시 만들려면
   `config_gerrit_cole.yaml` 의 `stage3.affine_method` 를 `none` 으로, `dataset.name` 을 다른 이름으로 바꿔 `bash preprocessing/run_all.sh` 를 실행한다.
3. **분석 설계로도 통제:** game 안 비교, game 단위 요약(game 마다 같은 비중), game 별 결과 병기, `game_pk` 단위 평가 split.
4. **RQ3:** 변환은 평가 game 을 포함한 모든 game 의 준비 자세로 맞춘다 (`fit_scope = per_game affine S (transductive)`). 준비 자세는 투구 시작 전 정보라
   cutoff 를 넘지는 않지만, 엄격한 held-out 평가에는 학습 game 만으로 template 을 만드는 방식이 필요하다 (아직 구현 안 함).
5. **보정 안 된 452 투구**(`affine_applied = False`)는 game 간 비교에서 따로 표시하거나 민감도 분석으로 제외해 본다.

## 제외한 대안

- 투구별 affine: 투구 자세 차이 자체를 지우므로 처음부터 제외.
- view 단위 보정: `manifest_v2_full.csv` 의 `camera_view` 가 6,131개 모두 `unknown` 이라 view 를 구분할 수 없다.

## 구현

- `config.py` `stage3.affine_method` (이 프로젝트 기본 `S`), `affine_group`, `affine_min_stance`, `affine_min_style`, `affine_scale_range`, `affine_max_aniso`, `affine_validate`, `affine_seed`.
- `s3_normalize.py` 의 `Affine` 클래스 (예전 파이프라인 방법을 그대로 옮기고 grouping 만 `game_pk`). `pose.npz` 에 `A`, `A_uncal`, `affine`(투구별 3×2), `affine_applied`, `affine_method="S"`, `coord_stream="A"`.
- feature registry: 좌표 feature 의 `coordinate_stream = A`, `fit_scope = per_game affine S (transductive)`.
