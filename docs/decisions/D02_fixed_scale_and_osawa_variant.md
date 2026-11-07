# D02. 크기 정규화: 투구별 고정 torso scale 유지 + Osawa 원정의는 별도 variant

| 항목 | 내용 |
|---|---|
| decision_id | D02 |
| 상태 | 결정 (설계 문서의 기본값과 같음) |
| 결정자·날짜 | 준호, 2026-11-06 (2026-11-07 affine 보정 좌표 기준으로 수치 갱신) |
| 영향 | 모든 거리·면적 feature. `osawa_*` 14개 시계열 feature 추가 |

## 질문

거리·면적 feature 를 무엇으로 나눌 것인가? (a) 투구마다 한 번 정한 고정 길이, (b) Osawa et al. 2025 처럼 매 frame 의 오른쪽 몸통 길이 `d(RS,RH)`.

## 선택: (a) 고정 scale 을 주 분석으로, (b) 는 `osawa_` 이름의 variant

- **L (고정 scale):** onset 직전 준비 자세 0.25 s 의 torso 길이(어깨 중심–골반 중심) 중앙값 → 없으면 같은 (투수, game_pk) 중앙값 → 없으면 PKH ±0.1 s.
  출처는 `s3_summary.csv` 의 `L_source` (stance 4,508 / game_median 535). 원점 = PKH 프레임 골반 중심 (투구마다 한 점).
- **이유:** 2D 에서는 몸통이 회전하거나 카메라 쪽으로 기울면 화면상 몸통 길이가 짧아진다. 매 frame 분모를 쓰면 이 투영 변화와
  관절 추정 오차가 모든 거리·면적 feature 의 분모에 섞여, 측정하려는 시점별 변동을 가리거나 키운다. Osawa 도 Discussion 에서
  시간에 따른 변화를 볼 때는 고정 기준(첫 frame 등)이 낫다고 언급했다. 설계 문서도 고정 scale 을 기본값으로 둔다.
- **Osawa 원정의 variant:** 문헌 재현·비교를 위해 분모만 다른 14개를 같이 계산한다 (거리 O01–O06, 면적 O16–O23).
  각도 O07–O14 와 ratio O15 는 scale 과 무관해 원정의와 값이 같으므로 variant 를 만들지 않는다. 대응표: `docs/mapping_tables.md` §2.
  두 정의는 **다른 이름**으로 저장한다 (`throw_forearm_len` vs `osawa_norm_rt_forearm_dist`).

## 구현 검증

- O03 (`osawa_norm_rt_hip_dist` = d(RS,RH)/d(RS,RH)) 은 정의상 1 이어야 한다 → 전체 투구에서 |값 − 1| 최대 **0** (`osawa_O03_max_abs_dev`).
  registry 에서 `decision = exclude_from_model (constant)`.
- 예전 날짜 기준 fallback L 은 `game_pk` 로 바꿔도 같다 (날짜 ↔ game_pk 1:1, D05). 보정 전 좌표 `A_uncal` 은 이전 run 의 정규화 좌표와 완전히 같다 (최대 차이 0).
- 고정 scale 정규화 뒤에 경기 단위 affine(D01)을 적용한다. affine 은 거리 비율을 방향마다 조금씩 바꾸지만 (비등방성 중앙값 1.21), 투구 안에서는 같은 변환이라 고정 scale 의 성질(frame 마다 분모가 흔들리지 않음)은 유지된다.

## 참고: 겉보기 뼈 길이 변동 (Q01)

실제 뼈 길이는 투구 중 변하지 않으므로 화면상 길이의 변동은 투영·추정 오차를 반영한다. main_FF 의 시작~BR* 구간 변동계수 중앙값 (affine 보정 좌표):
throw_forearm 0.227, lead_thigh 0.160, back_shank 0.153, throw_upperarm 0.140, lead_shank 0.094, back_thigh 0.084
(보정 전 좌표에서는 0.218, 0.156, 0.150, 0.134, 0.087, 0.081 — affine 이 방향별로 길이를 바꿔 조금씩 커졌다).
던지는 팔 전완의 변동이 가장 크다 → 던지는 팔 거리·면적 feature 는 해석에 주의 (`bonelen_cv_*` 열을 품질 공변량으로 사용 가능).
