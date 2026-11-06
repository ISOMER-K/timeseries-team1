# D01. 카메라 보정(game 단위 affine): `none` 채택 — `A` = `A_uncal`

| 항목 | 내용 |
|---|---|
| decision_id | D01 |
| 상태 | 결정 (팀 공유·리더 합의 필요: 설계 문서 기본값은 "보정 좌표 `A` 를 주 후보") |
| 결정자·날짜 | 준호 (전처리 담당), 2026-11-06 기록. 검증 자체는 2026-10 예전 파이프라인에서 수행 |
| 영향 | RQ1 game 간 비교, RQ2·RQ3 의 모든 pose 입력. 산출물 `pose.npz` 의 `A`, 모든 feature |

## 질문과 적용 범위

game 마다 중계 카메라의 위치·줌·기울기가 다르다. 투구별 원점(PKH 골반)·고정 scale(준비 자세 torso) 위에 **game 단위 affine 보정**을 더하면
camera 차이를 줄이면서 투구별 동작 차이는 남길 수 있는가?

## 후보

| 후보 | 보정 기준(anchor) | 변환 |
|---|---|---|
| `none` | — | 보정 안 함 |
| `S` | 준비 자세 12관절 평균 위치 | 일반 2D affine (x, y 모두) |
| `SH` | 준비 자세 | 가로 방향만 (x' = a·x + b·y + c, y' = y) |
| `M` | 준비 자세 + PKH + BR* (36점) | 일반 2D affine |
| `MH` | 준비 자세 + PKH + BR* | 가로 방향만 |

game 평균 자세는 다리 들기 400 ms 기준 quick/slow 두 무리의 평균을 같은 비중으로 합쳐 만들었고(투구 style 구성 차이가 game 평균을 흔들지 않게),
template = 분석 세트별 game 평균들의 평균. 변환은 scale 0.6~1.6, 비등방성 ≤ 1.6 일 때만 적용(그 밖이면 그 game 은 보정 안 함).

## 자료와 분할

- 예전 파이프라인 (`pipeline/s3_normalize.py`, 결과 `pipeline/fps30/`·`pipeline/fps60/` 의 `s3_validation.csv`, `s3_method_choice.json`).
  **이 파일들은 2026-11-06 컨펌 후 삭제됐다.** 아래 표의 수치가 남은 근거다 (처음 전달 묶음 `GerritCole_preprocessed_30fps` 의 `tables/s3_validation.csv`, `s3_method_choice.json` 에도 같은 결과가 있다)
- 분석 세트별 (main_FF_2022_23 은 66 game). game 구분 = 날짜 (지금 확인 결과 `game_pk` 와 1:1 이라 같은 grouping)
- **split-half:** game 마다 투구를 무작위로 반씩 나눠 한쪽(fit)으로 변환을 구하고 다른 쪽(eval)에서 평가 (seed 0)

## 판단 기준 (사전에 정한 것)

평가 지점은 보정에 쓰지 않은 시점을 포함한다: stance, PKH, FS, PKH–BR* 중간(mid), BR*, PKH→BR* 골반 가로 이동.
- `between` = game 평균 자세들의 퍼짐 (torso 단위), `within` = game 안 투구 간 퍼짐
- 채택 조건 (셋 다 만족): 전체 지점 평균 between 감소 > 5%, 가장 나빠진 지점도 −15% 이상, within 변화 ≤ 10%
- 하나도 만족하지 않으면 `none`

## 결과 (30fps 세트 기준, 60fps 세트도 같은 결론)

| 방식 | 보정에 안 쓴 시점(FS, mid, 골반 이동)의 between 감소 | 전체 지점 평균 | 가장 나빠진 지점 | within 최대 변화 |
|---|---|---|---|---|
| S | **−45%** (오히려 커짐) | −46% | −137% | 4.3% |
| SH | −30% | −27% | −57% | 4.7% |
| M | +8% | +1.4% | −43% | 4.7% |
| MH | +6% | +0.1% | −37% | 4.7% |

main_FF_2022_23 의 between (torso 단위, eval 절반):

| 시점 | none | S | SH | M | MH |
|---|---|---|---|---|---|
| stance | 0.079 | 0.080 | 0.084 | 0.079 | 0.082 |
| PKH | 0.046 | 0.108 | 0.069 | 0.059 | 0.056 |
| FS | 0.101 | 0.138 | 0.112 | 0.083 | 0.090 |
| mid | 0.059 | 0.111 | 0.085 | 0.058 | 0.064 |
| BR* | 0.086 | 0.142 | 0.105 | 0.063 | 0.072 |

## 채택과 이유

**`none`.** 네 방식 모두 기준 미달이었다.
- stance 기반(S, SH)은 fit 에 쓴 stance 에서조차 eval 절반의 game 간 차이를 줄이지 못했고, 다른 시점에서는 오히려 키웠다.
  → game 평균 stance 에 카메라 외의 차이(투구 style, 실제 자세 변화, 추정 잡음)가 섞여 있어 그 차이를 "카메라"로 보고 맞추면 다른 시점이 틀어진다.
- 동작 시점을 쓴 M·MH 는 평균적으로 조금 줄였지만 특정 지점을 크게 악화시켰고, 동작 시점을 anchor 로 쓰는 방식은
  **game 간 실제 동작 차이를 지울 수 있어** 설계 문서도 경계한다.
- within 은 모든 방식에서 거의 변하지 않았다 (4~5%) → 보정이 투구별 차이를 지우지는 않았지만, game 간 차이도 줄이지 못했다.

## 제외한 대안

- 투구별 affine: 투구 자세 차이 자체를 지우므로 처음부터 제외.
- view 단위 보정 재시험: 새 자료(`manifest_v2_full.csv`)의 `camera_view` 가 6,131개 모두 `unknown` 이라 view 를 구분할 수 없다. **재시험 불가 → 여기서 종결.**

## 구현에 반영한 것

- `ts_common.AFFINE_METHOD = "none"`, `pose.npz` 에 `affine_method="none"`, `coord_stream="A_uncal"` 저장, `s3_summary.csv` 의 `affine_method` 열.
- feature registry 의 `coordinate_stream` 열 = `A_uncal`.
- 키 이름은 호환을 위해 `A` 로 유지한다. **`A` 를 "camera 보정 좌표"라고 부르지 않는다.**

## 남은 불확실성과 분석 쪽 원칙

- game 간 차이에는 camera 차이와 실제 동작 차이가 섞여 있다. 2D affine 으로는 3D 시점 차이를 복원할 수 없다.
- 그래서 camera 는 **분석 설계로 통제**한다: game 안 비교(같은 camera 조건), game 단위 요약(game 마다 같은 비중), game 별 결과 병기,
  game_pk 단위 평가 split. RQ1 에서 "game 안 변동"과 "game 간 평균 차이"를 분리해 보고한다.
- 보고서 표현: "camera 차이를 제거했다" (X) → "camera 보정은 검증 기준을 통과하지 못해 적용하지 않았고, game 단위 분석 설계로 통제했다" (O).
