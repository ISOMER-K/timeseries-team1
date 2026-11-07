# 인수인계 문서 (사람용) — 전처리·정렬·feature 연구 로그

작성: Junho Youm 담당 파트 (Data Preprocessing & Temporal Alignment)
대상: 팀원 (김동후, 김지혜, 이창민)
최종 갱신: 2026-11-07 (v2 + 경기 단위 affine 카메라 보정 적용 — affine 버전)

이 문서는 "무엇을, 왜, 어떻게 했는지"를 연구 로그처럼 정리한 것이다. 코드 수준의 세부 사항(변수, 배열 모양, 함정)은 `handoff_ai_en.md` 에 있다.

결과 폴더의 파일 경로·키 설명은 `docs/results_README.md` 에 있다.

**읽는 순서:** 0절(현재 상태) → **6절(v2: 설계 문서와 맞춘 내용, 지금 쓰는 결과. 특히 6-3 카메라 보정)** → 7절(사용법) → `docs/decisions/` (결정 기록 D01–D07).
3~5절은 그 결론에 이르기까지의 연구 기록이다. 3~4절의 수치와 feature 이름(`r_elbow_angle` 등)은 그때 것이고, 5절에서 role 이름으로,
6절(v2)에서 일부 이름이 다시 바뀌었다 (`trunk_tilt_deg` → `proj_trunk_tilt_deg`, `@br` → `@br_proxy` 등 — `docs/mapping_tables.md` §4).

> **분석 범위: 우투수 Gerrit Cole 한 명.** 코드에는 좌투수 처리 기능(5절)이 남아 있지만 이번 분석 범위 밖이다.

---

## 0. 한눈에 보기

| 항목 | 상태 |
|---|---|
| 원본 후보 투구 | 6,131개 (FF 5,619 / SI 512 — v2 manifest 기준, 4개 구종 수정), keypoint NPZ 5,977개 |
| 투구·경기 ID | `pitch_uid` (6,131개 모두 고유 = 투구당 영상 1개), `game_pk` 227개 (날짜와 1:1) |
| 영상 선별 후 | 5,389개 |
| 분석 대상 (이벤트 검출·구간 타당성 통과) | **5,043개** |
| 카메라 보정 | **경기 단위 affine (방식 S, 준비 자세 기준)** — 204/226 경기, 4,591/5,043 투구에 적용. `A` = 보정 좌표, `A_uncal` 함께 저장. split-half 검증 기준은 미달 (6-3절, D01) |
| DBA 정렬 성공 (`dtw_ok`) | **4,926개** (main set 1,610 / 1,622) |
| 시계열 feature | 96개 (프레임 단위) + feature 별 valid / interp mask |
| 요약 feature | 295개 열 (투구 단위, meta 포함) |
| feature registry | `feature_dictionary.csv` 391행, 27열 (정의 + 계산 범위 + 비워 둔 결과 열) |
| RQ3 입력 | cutoff(FS, BR*) 별 S/U/T/Q + prefix DTW (`features/rq3_inputs/`) |
| 투구 위치 라벨 | **붙임** — `data/labels/labels_context.csv` (13-zone, 판정, 볼카운트). pose 입력과 분리 |
| 결과 위치 | `data/runs/gerrit_cole_v2_affine/` — `bash preprocessing/run_all.sh` 로 단계 1(영상 선별)부터 한 번에 만든 결과, 중간 결과 모두 보존 |
| 프레임률 | **모든 결과 30fps 통일** (60fps 원본 해상도 이벤트 시각은 보조 설정으로만, 주 결과에는 없음) |
| 계보 왕복 검증 | 11개 항목 × 32 투구 (16 game) 모두 통과 |

분석 세트 (단계 3 대상 5,043개 기준)

| 세트 | 정의 | 투구 수 |
|---|---|---|
| `main_FF_2022_23` | FF, 2022–23 시즌, 원본 60fps | 1,622 |
| `compare_2016_17_30fps` | 2016–17 시즌, 원본 30fps (FF + SI) | 1,236 |
| `extension_60fps` | 그 외 60fps 영상 | 2,163 |
| `other` | 나머지 | 22 |

---

## 1. 연구 질문과 이 파트의 역할

- **RQ1 Motion Consistency:** 같은 투수의 반복 투구에서 동작의 시간적 패턴이 얼마나 일정한가
- **RQ2 Pitch Location Association:** 동작의 시간적 변동이 투구 위치와 관련 있는가
- **RQ3 Pitch Location Prediction:** 시간적 pose feature 로 투구 위치를 예측할 수 있는가

이 파트의 역할은 방송 영상에서 뽑은 2D keypoint 를 "투구 간 비교가 가능한 시계열"로 만드는 것이다. 정제, 이벤트 검출, 정규화, 시간 정렬, feature 가 여기에 해당한다.

발표(제안서)에서 약속한 것 중 이 파트와 관련된 핵심은 세 가지다.
- 3D 복원 없이 2D 관절 시계열로 분석한다 (Novelty 표).
- 정렬 후 궤적이 겹치는 것을 일관성의 증거로 해석하지 않는다. 템포 정보는 따로 보존한다 (5-1 Note).
- 개별 투구 단위로 동작과 위치의 관계를 본다. 조건별 대표 동작끼리 비교하는 기존 연구 방식과 다르다.

---

## 2. 데이터 출처

- **Picklebot-2M** (Hugging Face, Henry Freed): MLB 투구 기록 + Baseball Savant 영상 링크, 2016–2023
- Gerrit Cole 의 포심(FF)과 싱커(SI) 6,131개
- 이창민 님이 RT-DETR R50 으로 투수를 검출하고 ViTPose Base (COCO-17) 로 keypoint 를 추출했다. 결과는 `data/raw/keypoints/*.npz`
- 카메라: 중견수 쪽 방송 카메라 (투수 뒤쪽). 경기마다 각도가 조금씩 다르다.

**원본 추출에서 발견한 문제.** 원본 추출은 detection confidence 가 높은 구간만 남기는 방식("pitcher_visible_segment")이었다. 그래서 다리를 드는 순간 confidence 가 떨어져 구간이 끝나거나, 최고점 이후부터 시작하는 영상이 많았다. 단계 1 제외와 단계 4 검출 실패의 대부분(약 91%)이 이 구간 설정 때문이다. 원본 영상에서 동작 기준으로 구간을 다시 추출하면 상당수를 되살릴 수 있다 (재추출 후보 목록: `pipeline/s1_reextract.csv`).

---

## 3. 전처리 연구 로그 (단계 1~5)

실행 순서는 1 → 2 → 4 → 3 → 5 이다. 단계 3(정규화)은 원점과 크기 기준을 이벤트 시점에서 잡기 때문에 단계 4(이벤트 검출) 뒤에 한다.

### 단계 1. 영상 단위 선별 (6,131 → 5,381)

**무엇을:** 분석에 쓸 수 없는 영상을 영상 단위로 뺐다.

| 제외 사유 | 수 | 기준 |
|---|---|---|
| keypoint 파일 없음 | 154 | |
| 던지는 팔 신뢰도 부족 | 28 | 원본 추출 단계 판정 |
| 투구 동작 없음 | 395 | 다리 들기 폭·손목 속도가 정상 영상 분포의 1% 미만 |
| 하체가 화면 밖 | 64 | 양 발목 저신뢰 프레임 > 50% 또는 박스가 화면 아래에 닿는 프레임 > 30% |
| 카메라 구도가 다름 | 93 | 같은 날짜(경기) 중앙값 대비 박스 세로 위치 > 40px 또는 크기 log 차이 > 0.25 |
| 투수가 너무 작음 | 8 | 박스 높이 중앙값 < 120px |
| 슬로모션 | 8 | 동작 시작~릴리스 > 2.2초 |

**고민과 선택**
- **기준값 근거:** 원본 추출에서 문제없이 끝난 영상(success)의 분포에서 정했다. 임의로 정하지 않기 위해서다.
- **경기 proxy:** 경기 ID 가 없어서 같은 날짜를 같은 경기로 본다.
- **가로 이동은 제외하지 않음:** 처음에는 박스 가로 위치 차이도 제외했다. 그런데 확인해 보니 가로로만 밀린 영상은 정상 화면이었다(카메라 좌우 패닝, play-065602f8). 크기가 다른 영상은 포수 쪽 화면이었다(play-556ce031). 그래서 가로 이동만으로는 제외하지 않는다.
- **포수 시점 자동 검출 포기:** 박스 비율로 포수 시점 화면을 찾아보려 했는데 정상 화면도 많이 걸려서 그만뒀다. 투수만 검출된 데이터라 다른 단서가 없다.

### 단계 2. 프레임 단위 정제

**무엇을:** 프레임마다 좌표를 정리했다. 바뀌는 것은 좌표값과 "이 값을 왜 지웠는지" 표시뿐이다.

1. **30fps 통일:** 60fps 영상은 짝수 프레임만 남겨 30fps 로 줄였다. 장면 전환 점수는 버리는 프레임 것까지 반영(두 프레임 중 큰 값)한다. 시즌마다 fps 가 달라서 같은 조건으로 비교하기 위해서다. 대가로 이벤트 시각 정밀도가 약 ±33ms 가 된다.
2. **추적 끊김 구간 제거:** 박스 중심이 한 프레임에 박스 높이의 50% 넘게 이동, 또는 박스 크기가 1.5배 넘게 변하면서 중심이 25% 넘게 이동, 또는 장면 전환 점수 > 0.3 이면 끊김으로 본다. 끊김 사이 구간 중 투구 동작이 담긴 구간을 골랐다 (무릎 높이 변화 폭, 길이, 매끄러움으로 점수).
3. **저신뢰 좌표 제거:** confidence < 0.3 → 결측
4. **튀는 점 제거:** 앞뒤 프레임 모두와 몸통 길이 0.3배 넘게 떨어져 있고, 앞뒤 프레임끼리는 가까운 점만 결측으로 둔다.
5. **짧은 공백 보간:** 2프레임(약 0.07초) 이하 공백만 직선으로 채우고 `interpolated` 로 표시한다. 영상 앞뒤 공백은 채우지 않는다.
6. **평활화:** Savitzky–Golay 2차, 5프레임

**튀는 점 규칙을 바꾼 이야기 (중요).** 처음에는 "5프레임 중앙값에서 멀리 떨어진 점"을 이상치로 지웠다. 그런데 30fps 로 바꾸자 릴리스 순간 손목 결측으로 빠지는 main 투구가 5개에서 95개로 늘었다. 확인해 보니 이 규칙은 60fps 에서도 릴리스 순간 실제 손목 움직임을 89% 투구에서 지우고 있었다. 60fps 에서는 보간이 다시 채워서 드러나지 않았던 것이다. 그래서 "한 프레임만 튀었다가 돌아오는 점"만 지우는 규칙으로 바꿨다. 릴리스 순간 손목이 지워지는 비율이 30fps 기준 13% 로 줄었다.

### 단계 4. 이벤트 검출

| 이벤트 | 정의 |
|---|---|
| **PKH** (다리 최고점) | 골반 기준 왼무릎 높이 최대. 진폭 < 0.5 torso 이면 "다리 들기 없음", 영상 시작 0.05초 안이면 "최고점 이후에 시작"으로 실패 처리 |
| **onset** (동작 시작) | PKH 이전, 무릎이 정지 높이 + 진폭 10% 를 마지막으로 넘는 순간 (PKH 1초 이내). 없을 수 있음 |
| **BR** (release 근사) | PKH + 0.5~1.3초 안에서 오른손목 속도 최대 |
| **FS** (앞발 착지) | PKH + 0.2초 ~ BR 사이, 왼발목이 착지 위치(BR~BR+0.3초 발목 위치) 0.08 torso 안에 들어오고 속도가 최대의 10% 아래로 떨어진 첫 순간. 안 되면 발목 속도 급감 시점 |

**고민과 선택**
- **BR 을 FS 보다 먼저 찾는다:** 처음에는 FS 를 먼저 찾고 그 뒤에서 BR 을 찾았는데, FS→BR 이 0에 가까운 투구가 많이 생겼다.
- **BR 창을 넓히지 않는다:** 0.3~1.8초로 넓혀 봤더니 팔로스루 이후 손목 움직임을 잡는 경우가 늘었다 (범위 밖 162 → 393). 그래서 원래대로 뒀다.
- **구간 타당성은 시즌별 robust 범위로 판정:** 처음에 고정 범위(예: 다리 들기 0.2~0.7초)를 썼다가 근거가 없다는 지적을 받았다. 그래서 시즌별 중앙값 ± 4 × robust SD(1.4826 × MAD)로 바꿨다. 30fps 라 robust SD 가 49.5ms 처럼 프레임 단위로 양자화된다.
- **결과:** 검출 실패 225개(최고점 이후 시작 149, 다리 들기 없음 64, 릴리스 손목 없음 11, 릴리스가 영상 끝 1), 구간 범위 밖 120개 → 분석 대상 5,036개
- **다리 들기 무리:** 다리 들기 시간이 약 330ms / 470ms 두 무리로 나뉜다. 400ms 기준으로 quick/slow 로 표시했다(`style`). 와인드업·세트 포지션 차이로 추정하지만 확인하지는 않았다.
- **시즌별 템포 변화:** 최고점→릴리스 중앙값이 2016–21년 약 868ms 에서 2022년 901ms, 2023년 934ms 로 길어졌다.

### 단계 3. 좌표 정규화

**무엇을:** 12관절(어깨~발목)을 아래 기준으로 정규화했다.
- **원점:** PKH 프레임의 골반 중심. 투구마다 한 점으로 고정
- **크기 L:** 준비 자세(onset 직전 0.25초)의 몸통 길이 중앙값. 없으면 같은 경기 중앙값
- **방향:** y 를 위쪽 + 로 뒤집음

**고민과 선택**
- **프레임마다 다시 정규화하지 않는다:** Osawa et al. 도 Discussion 에서 프레임별 몸통 크기 정규화는 시계열 분석에 부적절할 수 있다고 했다. 우리는 투구마다 고정된 기준을 쓰므로 이 권장과 맞다.
- **카메라 각도 보정은 하지 않는다:** 경기 단위 affine 보정을 4가지 방식으로 시험했다. 경기마다 투구를 반으로 나눠 한쪽으로 맞추고 다른 쪽으로 평가했다. 결과는 모두 기준 미달이었다.
  - S: 경기 간 차이 −45% (오히려 커짐)
  - SH: −30%
  - M: +8% 지만 전체 시점 기준 +1.4%, 가장 나빠진 시점 −43%
  - 2D 에서 카메라 각도 차이는 몸이 도는 정도에 따라 다르게 나타나서 하나의 변환으로 바로잡을 수 없다.
  - 그래서 카메라 차이는 분석 설계로 처리하기로 했다: 경기 안 비교(within-game centering), 경기 랜덤효과, 경기 단위 데이터 분할.
  - **(2026-11-07 갱신)** 이후 팀 계획(보정 좌표 `A` 를 주 입력)에 따라 이 프로젝트는 방식 S 를 적용한다. 검증 결과는 그대로 기록하고 분석 설계 통제도 함께 쓴다 (6-3절, D01).

### 단계 5. DTW 시간 정렬 (기존)

**무엇을:** 투구마다 템포가 달라서, 같은 동작 단계끼리 비교하려고 시간축을 맞췄다.
- **기준 영상:** 4개 이벤트가 모두 있고 범위가 정상인 투구 중 가장 짧은 것 (play-e5e179f9, 2017 FF, 77프레임 2.57초)
- **방식:** subsequence DTW. 기준 영상의 각 프레임에 대상 프레임을 하나씩 대응시키고, 시작·끝은 자유로 둔다. 대응된 첫/끝 프레임에서 대상 영상을 자른다. 한 걸음에 0~3프레임 전진하고 0 전진은 연속 금지로 해서, 몇 프레임에 몰리는 퇴화를 막았다.
- **검증:** 이벤트는 정렬에 쓰지 않았으므로 정렬 후 이벤트 위치로 독립 검증할 수 있다. PKH·BR 이 ±5프레임 안에 맞은 투구가 98%, 성공(`dtw_ok`) 4,829개.
- **한계:** 기준이 투구 1개라 그 투구의 특이성이 영향을 준다. 팔로스루 구간은 압축된다. → 단계 7 에서 개선

---

## 4. 업그레이드 (단계 6~8, 2026-11)

발표 후 Related Work(Osawa 2025, Dobos 2025)와 Kim et al. 2025(DBA 대표 동작) 논문을 바탕으로 개선 방향을 정했다. 발표 방향과 맞는 것만 골랐다.

| 항목 | 상태 | 이유 |
|---|---|---|
| A-1 release 이후 정보 빼기 | 완료 (release window feature) | RQ3 정보 누수 방지 |
| A-2 confidence·측정 잡음 | 완료 (단계 6) | 동작 변동과 측정 변동 구분 (Dobos) |
| A-3 DBA template 재정렬 | 완료 (단계 7) | 투구 1개 기준의 치우침 제거 |
| A-5 몸 기준 좌표 | 완료 (feature `bc_*`) | 이동과 자세 분리 |
| phase 정의 | 완료 (`phase` 라벨) | Osawa phase 를 2D 조건에 맞게 조정 |
| A-4 Dobos 식 시간 정규화 | 보류 | RQ 에 필수는 아님. 정렬 방식 민감도 확인용으로 나중에 하나만 |
| 2D→3D 변환 | 안 함 | 발표 Novelty "without 3D reconstruction" 과 충돌 |
| 조건(존)별 대표 동작 비교 | 안 함 | 발표에서 차별화한 기존 연구(Kim et al.) 방식 |

### 단계 6. confidence 연결과 측정 잡음 추정

- **confidence 연결:** 기존 결과에는 keypoint confidence 가 없어서 원본 NPZ 에서 가져왔다. 원본 프레임 번호(`frame_indices`)로 맞췄고, 기존 좌표는 건드리지 않았다.
- **noise floor:** 준비 자세 구간(onset 직전 7프레임)은 투수가 거의 정지해 있다. 이 구간의 좌표 흔들림(1차 추세 제거 후 RMS)을 측정 잡음의 추정치로 썼다. stance 구간이 있는 투구는 4,502개다.
  - 오른쪽 관절과 몸통: 약 0.003~0.007 torso (몸통 길이의 1% 미만)
  - 왼무릎 0.022, 왼손목 0.015, 왼발목 0.016 은 더 크다. 실제 미세 동작(글러브 손, 앞다리 준비)이 섞인 것으로 보인다. 그래서 이 값은 측정 잡음의 **보수적(큰 쪽) 추정치**다.
- **phase 별 confidence:** 오른손목 confidence 가 windup 0.92 → arm action 0.69 로 크게 떨어진다. Dobos 가 보고한 "동작 후반일수록 측정 오차가 커진다"와 같은 양상이다. RQ1 에서 arm action 구간 분산이 크게 나오면 이 점을 함께 고려해야 한다.

### 단계 7. DBA template 과 재정렬

**목표:** 투구 1개 대신 여러 투구를 평균 낸 "콜의 평소 투구 동작" template 을 만들고, 모든 투구를 다시 정렬한다.

**과정에서 생긴 일 (중요)**
1. **첫 시도:** 단계 5 의 비대칭 경로(template 프레임마다 투구 프레임 1개 대응)로 평균을 냈다. 그러자 template 이 빠른 동작 구간에서 점점 느려졌다.
   - arm action 구간에서 template 프레임당 실제 프레임 0.57개, 같은 프레임 반복 44%
   - template 의 착지→릴리스가 7프레임이 됐다. 실제 투구 중앙값은 4프레임이다.
2. **수정:** 원래 DBA 방식처럼, 잘린 구간 전체를 대칭 DTW(끝점 고정, 대각선 ±25% band)로 맞추고 대응된 **모든** 프레임을 평균했다. arm action warp ratio 가 0.85 로 돌아왔다 (단계 5 는 0.83).
3. **반복 문제:** 반복을 계속하면 평균이 매끄러워지면서 peak 이 깎이고 정렬 비용이 다시 올라갔다 (0.0126 → 20회 후 0.0156). 그래서 정렬 비용이 가장 낮은 template 을 고르는 early stopping 을 넣었다. 결과적으로 **1회 갱신한 template** 이 선택됐다.

**결과**
- **member:** main set 중 단계 5 `dtw_ok` 1,592개. 카메라·fps 조건이 같은 세트만 template 에 쓰고, 다른 세트는 정렬만 한다.
- **template 이벤트 위치:** PKH 11, FS 35, BR 40 (77프레임 중). onset 은 대부분 투구에서 잘린 구간 바로 앞이라 추정이 불안정하다(n=50).

| 지표 | 단계 5 (최단 투구 기준) | 단계 7 (DBA template) |
|---|---|---|
| dtw_ok | 4,829 | **4,925** |
| PKH ±5프레임 | 98.0% | 98.6% |
| FS ±5프레임 | 98.2% | 99.3% |
| BR ±5프레임 | 98.1% | 99.1% |
| FS ±2프레임 | 88.2% | 83.0% |

FS ±2 만 조금 낮아졌다. template 의 착지→릴리스가 5프레임이라 4프레임인 투구와 1프레임 어긋나는 경우가 많기 때문으로 보인다.

**한계:** template 길이(77)와 대략적인 구간 배치는 단계 5 기준 영상에서 물려받았다. 모양은 1,592개 평균이다.

**주의:** 6번 섹션(지혜 님) 그림은 단계 5 정렬 기준이다. 최종 보고서에서는 단계 7 정렬로 다시 맞춰야 한다.

### 단계 8. Feature engineering

**저장 형식은 두 종류**
- **시계열 feature (74개, 프레임마다 값):** 같은 값을 세 가지 시간축으로 저장했다.
  - 원래 시간축 (`features_ts_30fps.npz`): 실제 시간 기준. 260MB 라 공유할 때는 코드로 다시 만드는 편이 낫다 (`compute_ts_features`).
  - DBA 정렬축 (`features_aligned_dba.npz`, 투구 × 77 × 74): 같은 프레임 번호 = 같은 동작 단계. RQ1/RQ2 시점별 비교용
  - release window (`features_release_window.npz`, 투구 × 37 × 74): release 직전 1.2초. **RQ3 입력용**. release 이후 정보가 없다. 4,825개는 37프레임이 다 있고, 나머지는 앞부분이 NaN.
- **요약 feature (투구당 1행, `features_scalar.csv`):** 머신러닝·통계 모형에 바로 넣는 형태. 설명표는 `feature_dictionary.csv`

**시계열 feature 묶음**

| 묶음 | 내용 | 출처 |
|---|---|---|
| 몸 기준 좌표 (24) | 매 프레임 골반 중심을 원점으로 한 12관절 좌표 (A-5) | Kim et al. |
| 골반 이동 (2) | PKH 골반 기준 골반 위치 = stride 이동 | |
| 관절 각도 (8) | 양쪽 팔꿈치·어깨·hip·무릎 (2D projected) | Osawa, Dobos |
| 몸통 (2) | 기울기, 화면상 길이 (전방 굴곡 proxy) | Dobos 근사 |
| 회전 proxy (7) | 어깨·골반 좌우 간격(부호 있음), 높이 차, 너비, 너비 비율 | Osawa |
| 거리 (10) | 위팔·팔뚝·몸통 측면·허벅지 길이, 발목 간 거리 등 | Osawa, Dobos |
| 면적 (8) | 관절 삼각형 면적 | Osawa |
| 속도 (8), 각속도 (5) | 손목·팔꿈치·발목·골반 등 | |

**요약 feature 묶음:** 구간 시간, 이벤트 시점 값(PKH·FS·BR), release 지점, 속도 정점, 회전 타이밍, phase 요약(windup·stride·arm action 의 평균·최소·최대), 일관성(template 대비 RMSE, warp ratio), 품질

**만들었다가 뺀 것**
- **손목 속도 정점 시각:** release 를 "손목 속도 최대"로 정의했기 때문에 항상 0 이다.
- **kinematic sequence 순서 판정 (골반→어깨→팔꿈치→손목):** 30fps 에서는 전체가 2~3프레임 안에 일어나 판별되지 않는다 (전부 0).
- **회전 최소 시각:** 처음에는 |어깨 간격| 이 최소인 프레임으로 잡았는데 0/33ms 로만 나왔다. 그래서 어깨·골반 간격이 음수→양수로 바뀌는 순간을 프레임 사이 선형보간으로 구하는 방식(`tcross_*`)으로 바꿨다.
  - 결과: 골반이 release 약 184ms 전, 어깨가 약 161ms 전에 축을 지난다. 골반이 먼저 돈다(`sep_lag_ms` 중앙값 9ms). 생체역학적 순서와 맞는다.

**해석 주의**
- **각도는 모두 화면에 투영된 값이다.** 실제 3D 각도로 해석하지 않는다. 특히 오른팔꿈치 각도는 팔이 카메라 축과 나란해지는 arm action 구간에서 급격히 작아진다(원근 효과). release 시점 값의 퍼짐이 크다(5~95%: 8°~127°).
- **골반 속도 정점은 신뢰도 낮음:** 대부분 release 프레임에 잡히는데, 골반이 돌면서 hip 중점이 화면에서 움직이는 겉보기 효과로 보인다.
- **일관성 feature(`cons_rmse_*`)는 main set template 기준이다.** 다른 세트는 카메라 차이까지 섞여 값이 커질 수 있다. 세트·경기 효과를 통제하고 써야 한다.

---

## 5. 일반화 파이프라인 (2026-11-05)

> 이번 분석은 우투수만 다룬다. 아래 좌투수 관련 내용은 코드 기능 설명으로만 남긴다.

**목표:** 다른 투수(좌투수 포함), 다른 프레임률, 다른 keypoint 형식, 다른 파일 구조가 들어와도 설정 파일만 바꿔 같은 코드로 처리한다.

**바꾼 것**

| 항목 | 이전 | 지금 |
|---|---|---|
| 설정 | 코드 안 상수 | 데이터셋별 YAML (`config_gerrit_cole.yaml`). 시간 파라미터는 모두 초 단위 |
| 관절 이름 | 해부학 좌우 (`r_elbow`, `l_knee`) | 역할 (`throw_elbow`, `lead_knee`) — 아래 표 |
| 좌투수 | 처리 못 함 | 역할 매핑 + 정규화 때 x 반전 (`mirrored`) → 우투수와 같은 feature 의미 |
| 프레임률 | 60→30fps 짝수 프레임 솎기만 | 정수비면 솎기, 아니면 선형 보간 재표집 (`stage2.target_fps`) |
| keypoint 형식 | COCO-17 고정 | COCO-17, Halpe-26, MediaPipe-33, OpenPose-25, H36M-17, custom index |
| 파일 형식 | NPZ 고정 | NPZ, CSV(wide·long), JSON, custom reader. 박스·timestamp·scene cut 이 없어도 됨 |
| 투수 수 | 1명 전제 | 여러 명: 기준 분포·경기 중앙값·구간 범위·template 을 모두 투수별로 계산 |
| 출력 위치 | `data/preprocessed`, `data/quality` 등 | `data/runs/<데이터셋 이름>/` 한 곳 |
| 단계 6 confidence | 원본 NPZ 를 다시 읽어 붙임 | 단계 2 부터 함께 저장 (`pose.npz` 의 `kp_conf`) |
| 카메라 보정 검증 코드 | 단계 3 에 포함 | 일반화 버전에서 한때 뺐다가(예전 코드는 2026-11-06 삭제) 2026-11-07 affine 버전에서 다시 넣음: 보정 4방식 + split-half 검증이 `s3_normalize.py` 에 있음 (`stage3.affine_method`) |

**역할 이름 (우투수 기준 예전 이름과 대응)**

| 역할 | 뜻 | 우투수 | 좌투수 |
|---|---|---|---|
| `throw_*` | 던지는 팔 | 오른쪽 | 왼쪽 |
| `glove_*` | 글러브 팔 | 왼쪽 | 오른쪽 |
| `lead_*` | 앞으로 내딛는 다리(hip·knee·ankle) | 왼쪽 | 오른쪽 |
| `back_*` | 뒷다리 | 오른쪽 | 왼쪽 |

예: `r_elbow_angle` → `throw_elbow_angle`, `l_knee_angle` → `lead_knee_angle`, `r_hip_angle` → `back_hip_angle`, `r_trunk_area` → `back_trunk_area`, `release_r_wrist_y` → `release_throw_wrist_y`.
요약 feature 의 `pitch`·`date`·`s5_dtw_ok` 는 `pitch_type`·`game_id`·`ref_dtw_ok` 로 바뀌었고, `pitcher_id`·`throws`·`mirrored` 가 추가됐다.

**검증 1: 예전 결과 재현 (Gerrit Cole 전체)**
- **단계 2 정제 좌표, 단계 4 이벤트:** 예전과 완전히 같다 (차이 0).
- **feature 계산 코드:** 예전 입력에 새 코드를 돌리면 예전 feature 와 완전히 같다 (차이 0).
- **달라진 점 1 — 예전 "슬로모션" 8개:** 예전 단계 1 은 다른 1차 검출기로 잰 "동작 시작~릴리스 > 2.2초"로 이 8개를 뺐다. 지금 이벤트로 재면 손목 속도(25~28 torso/s)와 최고점→릴리스(800~1000ms)가 모두 정상 범위라, 실제로는 정상 속도 영상으로 보인다. 그래서 슬로모션 규칙은 단계 4 로 옮겼고(같은 2.2초 기준), 이 8개는 걸리지 않는다. 그중 7개가 분석 대상에 들어가 5,036 → 5,043개가 됐다.
- **달라진 점 2 — 경기 중앙값 torso length:** 그 7개가 들어간 경기들의 중앙값이 바뀌어, 경기 중앙값 torso length 를 쓰는 투구 16개의 좌표가 조금 바뀌었다 (최대 0.008 torso).
- **달라진 점 3 — 좌표 정밀도:** 예전 feature 는 0.001 torso 로 반올림해 저장한 좌표로 계산했고, 지금은 반올림 없는 좌표를 쓴다. 차이는 feature 퍼짐에 비해 아주 작다. 예: release 시 팔꿈치 각도 차이 중앙값 0.1° (SD 42°).

**검증 2: 다른 형식 합성 시험 (332개 클립 부분집합, `dummy/test_generalization.py`)**

| 시험 | 만든 데이터 | 결과 |
|---|---|---|
| 좌투수 | 영상을 좌우 반전하고 관절 좌우 이름을 바꿈 → 좌투수 데이터. OpenPose-25 형식 JSON | 원래 우투수 결과와 같음. 좌표 차이 1e-6, feature 상대 차이 < 0.6% (각속도의 float32 반올림 증폭) |
| 투수 2명 | 위 좌투수 + 원래 우투수를 한 manifest 에 | 투수별로 따로 돌린 결과와 완전히 같음 (차이 0) |
| 다른 fps·형식 | 60fps 를 45fps 로 바꾸고 MediaPipe-33, wide CSV, 0~1 정규화 좌표, y 위쪽 +, 박스·timestamp 없음 → 30fps 로 보간 | 이벤트 검출 성공률 같음, 구간 시간 차이 중앙값 1ms 이하 (90%가 1프레임 이내) |
| reader | 같은 클립을 NPZ / wide CSV / long CSV 로 | 세 reader 결과가 같음 |

**새로 알게 된 것: release 순간 값은 프레임 위치에 민감하다**
45fps→30fps 시험에서 구간 시간은 거의 같았지만, release 프레임 한 장의 값은 크게 달랐다. 팔꿈치 각도 차이 중앙값이 27°(SD 37°), release 손목 높이 차이가 0.12 torso(SD 0.21)였다. 30fps 에서는 release 직전 손목이 반 프레임(16.7ms) 동안 약 0.4 torso 움직인다. 그래서 프레임 격자가 조금만 어긋나도 "release 프레임"이 가리키는 순간이 달라진다. 60fps 원본을 짝수 대신 홀수 프레임으로 솎아도 같은 이유로 값이 달라질 수 있다 (시험하지는 않음). RQ3 에서 release 한 프레임 값(`*@br`)에 크게 기대는 결과가 나오면 이 점을 함께 검토해야 한다. 구간 평균이나 release window 전체를 쓰는 feature 가 더 안정적이다.

---

## 6. v2: 설계 문서와 맞춘 보완 (2026-11-06)

팀 설계 문서(`project_design.md`, `project_design_detailed.md`, `AI_HANDOFF_project_design.md`, `team_execution_checklist.md`)와
우리 전처리·feature 를 비교했다. 결정은 세 갈래로 나눴다.
- **A. 문서 방식으로 바꿈:** game_pk grouping, 투구 ID, proxy 이름 정리, 원본 연결, 계보 왕복 검증, feature 별 mask, 정렬법 비교
- **B. 우리 방식 유지 + 문서 형식으로 기록:** 고정 torso scale, DBA template, role 이름 (카메라 보정은 처음에 "없음"으로 두었다가, 팀 계획에 따라 affine 버전에서 S 를 적용 — 6-3절)
- **C. 둘 다 둠 (용도 분리):** template 적합 범위, RQ3 입력(모두 만들고 범위 표시), native fps 이벤트(한 번 비교만, 주 결과는 30fps), smoothing variant

결정마다 후보·자료·기준·결과·채택 이유·한계를 `docs/decisions/` 에 기록했다.

| 결정 | 내용 | 문서 |
|---|---|---|
| D01 | 카메라 보정: 팀 계획에 따라 경기 단위 affine S 적용 (`A` = 보정, `A_uncal` 함께 저장). 4방식 모두 split-half 기준 미달 사실을 함께 기록. camera_view 가 전부 unknown 이라 view 단위 보정은 불가 | `D01_affine_game_level.md` |
| D02 | 고정 torso scale 유지, Osawa 원정의(매 frame 분모) 14개는 `osawa_*` variant 로 추가. O03 상수 검증 통과 | `D02_fixed_scale_and_osawa_variant.md` |
| D03 | DBA template 유지. template 길이는 짧은 클립에서 물려받은 한계 명시, 경로 품질 지표 추가 | `D03_dba_template.md` |
| D04 | 정렬법 비교 (DBA / 이벤트 구간 선형 / 전체 선형) | `D04_alignment_comparison.md` |
| D05 | keypoint 는 v1 유지, v2 manifest 에서 ID·label 만 결합 | `D05_keypoint_version_and_ids.md` |
| D06 | RQ3 입력은 빼지 않고 모두 만들어 범위를 표시 | `D06_rq3_inputs_scope.md` |
| D07 | 템포 정보 정리, native 60fps 이벤트, smoothing variant | `D07_timing_resolution_and_smoothing.md` |

### 6-1. 새 자료: ID 와 label (D05)

팀이 전달한 v2 manifest 는 **같은 6,131개 영상**을 투수 선택기 v2 로 다시 추출한 것이었다. 모델은 같고 투구 구간을 고르는 방식만 바뀌었다
(예: 한 클립이 frame 77–404 → 19–407 로 앞쪽이 길어짐, 겹치는 frame 좌표 차이 중앙값 0.0075 px). 그래서 keypoint 는 **원래 쓰던 v1 그대로** 두고,
v2 manifest 에서 식별 정보만, candidate_manifest 에서 label 만 가져왔다 (`prepare_inputs.py`).

- **game 구분:** `game_pk` 227개가 날짜 227개와 정확히 1:1 이었다 (더블헤더 없음). 예전 날짜 grouping 이 실제 game 구분과 같았다는 뜻이라
  **지금까지의 결과는 바뀌지 않는다.** 이름과 출처 기록(`group_source = game_pk`)만 바꿨다.
- **투구 단위:** `pitch_uid` 가 모두 고유 → 한 투구에 영상 여러 개인 경우가 없다.
- **구종 4개 수정:** v1 manifest 의 FF 3개가 SI, SI 1개가 FF 였다 (v2·candidate 가 일치). main 세트가 1,625 → 1,622 개.
- **label 표 (`data/labels/labels_context.csv`):**
  - zone: Baseball Savant 번호(1–9, 11–14, 포수 시점) → 분석용 `zone_id` 0–12 (안쪽 0–8, 바깥 9–12 = 좌상·우상·좌하·우하).
    안쪽 zone 에만 strike zone 을 [−1, 1]² 로 둔 대표 중앙점(±2/3), 바깥은 방향과 `outside=1` 만. **실제 공 좌표가 아니다.**
  - FF 5,619개: 바깥 zone 이 **64%** (zone 9: 1,209, zone 12: 1,186), 안쪽은 zone 당 141~394개. game 당 FF 중앙값 25개, game 당 zone 수 중앙값 9개.
  - 판정은 Ball / Called Strike 뿐 → **타자가 치지 않은 투구만** 있는 표본이다 (picklebot 원천의 한계).
  - 볼카운트는 67.5% 에만 있고 (있는 것은 모두 투구 전 기록 근거), 주자·점수·팀·구장은 비어 있다 → RQ3 context-only 기준 모델의 범위가 좁다.
  - **label 은 pose feature 파일에 넣지 않았다.** `video_id` 또는 `pitch_uid` 로 붙여 쓴다.
- **v2 에 없던 것:** `release_event_frame` 은 전부 비어 있고, `camera_view` 는 전부 unknown 이다. 그래서 추출본 release 와 우리 BR* 비교,
  view 단위 카메라 보정 재시험은 할 수 없었다.

### 6-2. 이름 정리: proxy 는 proxy 라고 부른다

발표와 설계 문서 모두 "2D 이고 3D 복원을 하지 않는다"는 입장이라 이름이 그 주장을 깎으면 안 된다.
`trunk_tilt_deg` → `proj_trunk_tilt_deg`, `sep_lag_ms` → `proj_sep_lag_ms`, `release_throw_wrist_*` → `wrist_at_brproxy_*`, `<f>@br` → `<f>@br_proxy`.
이벤트 표의 `br_idx` 등은 호환을 위해 그대로 두고 `br_definition = throw_wrist_speed_peak_proxy` 열을 붙였다.

### 6-3. 카메라 보정: 경기 단위 affine S 적용 (D01)

**처음 결정 (2026-11-06):** 예전 split-half 검증에서 네 방식 모두 기준 미달이라 보정하지 않았다 (`A` = `A_uncal`).

**바꾼 결정 (2026-11-07):** 팀의 앞으로의 계획이 "보정 좌표 `A` 를 주 입력"(설계 문서 기본값)이라, 같은 방법을 다시 구현해 **방식 S(준비 자세 기준 일반 affine)** 를 적용했다.
- 경기 평균 자세 = quick/slow 무리별 평균을 같은 비중으로 합침. template = 분석 세트별 경기 평균들의 평균. 경기 평균 → template 최소제곱 affine.
- 변환이 지나치면(특이값 0.6~1.6 밖, 비등방성 > 1.6) 그 경기는 보정하지 않는다 → 204/226 경기, 4,591/5,043 투구 보정. 나머지 452 투구는 보정 전 좌표.
- 적용된 변환: 특이값 0.63–1.29, 비등방성 중앙값 1.21 (한 방향을 약 20% 더 늘이거나 줄임), 뒤집힘 없음.
- S 를 고른 이유: 설계 문서가 stance 기반을 먼저 비교하라고 했고, M·MH 는 BR* 를 써서 RQ3 에 미래 정보가 섞이고 실제 동작 차이를 지울 수 있다.

**v2 데이터로 다시 한 검증 (`s3_validation.csv`):** 보정에 쓰지 않은 시점(FS, 중간, 골반 이동)의 경기 간 차이가
S **+45%** (커짐), SH +29%, M −9% (그러나 PKH 에서 +43%), MH −7%. 통과 기준(전체 > 5% 감소, 최악 ≥ −15%, game 안 변화 ≤ 10%)을 넘은 방식이 없다.
예전 결과와 같은 결론이다. **보정이 경기 간 차이를 줄이지 못하고 오히려 키운다.** 이유는 (1) 경기 평균 자세 차이에 카메라 외 차이가 섞여 있고,
(2) 준비 자세가 affine 을 정하기에 정보가 약하고, (3) 2D affine 으로 3D 시점 차이를 풀 수 없기 때문이다.

**그래서 함께 지킬 것**
- 보고서에 "camera 차이를 제거했다"고 쓰지 않는다. "경기 단위 affine 을 적용했으나 검증에서 경기 간 차이가 줄지 않았다"고 쓴다.
- 경기 간 결론은 보정 전 좌표(`pose.npz` 의 `A_uncal`)로도 같은지 확인한다. feature 전체를 보정 전으로 다시 만들려면 설정에서 `affine_method: none`, 다른 `dataset.name` 으로 `run_all.sh`.
- camera 는 분석 설계로도 통제한다: game 안 비교, game 마다 같은 비중의 요약, game 별 결과, game_pk 단위 split.
- RQ3: 변환은 평가 game 을 포함한 모든 game 으로 맞췄다 (`fit_scope = per_game affine S (transductive)`, D06).

### 6-4. 정렬: DBA 유지, 다른 정렬법과 비교 (D03, D04)

DBA template 은 affine 보정 좌표로 다시 만들었다: member 1,592개, iteration 2 선택 (정렬 비용 0.02065, 보정 전 좌표 0.01257 보다 큼), 이벤트 onset 0 / PKH 11 / FS 35 / BR* 40, dtw_ok 4,926.
이번에 처음으로 **정렬법 비교**를 했다. main_FF 중 1,486개를 같은 template 축에서 세 방식으로 정렬했다.

- **이벤트 대응:** 전체 선형(onset 과 BR* 두 점만 맞춤)은 PKH 를 ±2 frame 안에 맞춘 비율이 79% 뿐이다. DBA 는 PKH 99.5%, FS 94.3%, BR* 99.1%.
- **phase 별 분산 순위 (release 이전):** 8개 feature 중 6개는 세 방법 모두 같다. 예: 던지는 팔꿈치 각도 arm_action > stride > windup.
  앞무릎 각도와 손목 가로 위치(`bc_throw_wrist_x`)는 방법에 따라 순위가 바뀐다. (보정 전 좌표에서는 손목 높이·손목 속도가 바뀌었다 → 정렬법 민감도는 좌표 보정에 따라서도 달라진다.)
- **분산 크기:** DBA 가 대부분 가장 작다 (이벤트 사이도 자세로 맞추기 때문). 다른 방법은 대체로 0.9~1.6배.

**해석 지침:** 세 방법에서 같은 결론(phase 순위 등)은 "정렬에 강건"하다고 쓸 수 있다. 바뀌는 것은 해석을 보류하거나 함께 보여 준다.
분산의 크기 비교는 같은 정렬법 안에서만 한다.

DBA 경로에는 0-step(같은 frame 반복)이 투구당 약 26개 있다. 그래서 frame 수 비율인 `warp_ratio_*` 가 1보다 작게 나오고 템포를 그대로 뜻하지 않는다 → QC 로만 쓴다.

### 6-5. 템포: DTW 로 사라지는 정보를 따로 남긴다 (D07)

| 정보 | 열 | 역할 |
|---|---|---|
| 이벤트 구간 실제 길이 | `d_*_ms` | **주 템포 정보** |
| 같은 구간, 60fps 원본 해상도 | `d_*_ms_native` | **주 결과에는 없음** (30fps 통일). 비교용으로 한 번 계산해 보고 D07 에 기록 |
| time map | `features_aligned_dba.npz` 의 `time_at_template` | 정렬 지점마다 실제로 몇 초에 도달했는지 |
| 구간별 대응 시간, warp profile | `tmap_*_ms`, `warp_dev_*` | 보조 템포 정보 |
| frame 수 비율 | `warp_ratio_*` | QC 용 |

알게 된 것:
- **time map 은 전체 템포는 잘 보존한다** (`tmap_prerelease_ms` vs `d_onset_br_ms` 상관 0.948). 하지만 template 의 arm_action 은 5 frame 뿐이라
  짧은 구간의 템포는 time map 으로 읽으면 안 된다 (`tmap_arm_action_ms` vs `d_fs_br_ms` 상관 −0.01).
- **60fps 로 이벤트를 다시 잡아 비교해 보면** 대부분 반 frame(16.7 ms) 정도 바뀐다. 그런데 **FS→BR\* (약 140 ms) 는 30fps 값과 상관이 0.38** 밖에 안 되고,
  투구 간 SD 가 46 → 36 ms 로 줄었다. 30fps 의 FS→BR* 퍼짐 상당 부분이 양자화·FS 검출 잡음이라는 뜻이라 이 구간은 탐색적으로만 쓴다.
  비교는 한 번 해 본 것이고, **30fps 통일 원칙에 따라 주 결과에는 60fps 열을 넣지 않았다** (`config_gerrit_cole_native60.yaml` 로 필요할 때만).

### 6-6. feature bank 확장 (A7, B2, D1, D2, C4)

- **새 시계열 후보:** 손목–어깨 상대 위치(`wrist_rel_shoulder_x/y`, `throw_wrist_shoulder_dist`), 화면상 방향각(`proj_shoulder_line_deg`,
  `proj_hip_line_deg`, `proj_throw_arm_deg`), 정강이 길이(`lead/back_shank_len`), Osawa 원정의 14개(`osawa_*`). 74 → 96개.
- **방향각에서 생긴 일:** 처음에는 투구마다 각도를 이어 붙이는(unwrap) 방식으로 만들었다. 그런데 어깨선·골반선이 회전 중 화면에서 겹치면(길이 ≈ 0)
  어느 쪽으로 돌았는지 잘못 세어, 같은 자세인데 투구마다 값이 ±360° 갈라졌다 (예: BR* 시점 어깨선 −350° ~ +385°).
  PKH 기준으로 맞춰도 뒤쪽 이벤트에서는 여전히 갈라졌다. 그래서 **frame 마다 고정된 360° 창 안으로 접는 방식**으로 바꿨다.
  창의 경계는 자료에서 거의 나오지 않는 방향으로 골랐다 (release 이전 전체 frame 과 PKH·FS·BR* frame 각각에서 경계 근처 비율이 가장 작은 방향:
  어깨선 70°, 골반선 95°, 던지는 팔 180°). 처음에는 전체 frame 만 보고 골랐는데(던지는 팔 355°), 그러면 BR* 순간의 17% 가 경계 근처에 걸렸다
  → 이벤트 frame 도 함께 봐야 한다. 이 경계는 Cole·center-field 카메라 기준이라 **다른 투수·카메라에서는 다시 정해야 한다** (`stage8.orient_center_deg`).
  경계는 보정 전 좌표에서 정했고, affine 보정 좌표에서 경계 근처 비율을 다시 확인했다 (어깨선 0.23%, 골반선 0.08%, 던지는 팔 0.71% — 보정 전과 거의 같음).
- **새 요약 후보:** 이벤트 사이 변화량(`delta_pkh_to_fs_*`, `delta_fs_to_br_proxy_*`), phase 요약에 SD·range 추가, 손목 경로 길이,
  겉보기 뼈 길이 변동(`bonelen_cv_*`, QC). 던지는 팔 전완 길이의 변동계수가 0.23 으로 가장 크다 → 던지는 팔 거리·면적은 해석 주의.
- **feature 별 mask:** `features_ts.npz` 에 `valid_mask`, `interp_mask`, `timestamps_sec`, `frame_indices` 를 같이 저장했다.
  필요한 관절 중 하나라도 보간값이면 interp 로 표시한다 (미분 feature 는 앞뒤 frame 포함). 유효값 중 보간 포함 0.5%.
- **smoothing variant:** `features_ts_nosmooth.npz` (평활화만 뺌). 위치·각도는 차이가 작지만 **각속도는 크게 달라진다**
  (팔꿈치 각속도 p95 차이 284°/s, 값 SD 375°/s). 미분 feature 는 평활 여부에 결론이 흔들리는지 꼭 확인해야 한다.
- **registry:** `feature_dictionary.csv` 에 설계 문서가 요구한 열을 추가했다. 정의 쪽(`variant_id`, `coordinate_stream`, `available_at`,
  `alignment_scope`, `fit_scope`, `mask_rule`, `source_relationship`, `osawa_id` 등)은 채웠고, 결과 쪽(`qc_result`, `rq1~3_result`,
  `decision`)은 **비워 두었다** — RQ 담당자가 채운다.
- **미구현(나중 후보):** 좌우 비대칭(G07), 부호 있는 면적(G08), 구간 시간 비율(T05). 관절 간 협응(T08)은 가설을 먼저 정해야 해서 RQ1 담당에게 넘긴다.

### 6-7. RQ3 입력 (C1, C2, D06)

RQ3 는 "release 이전 동작"만 써야 한다. 그런데 DBA 경로와 template 은 (1) 투구 전체를 보고 만들었고 (2) 평가할 game 의 투구도 들어가 있다.
그래서 **cutoff 이전 frame 만으로** 다시 만든 입력 묶음을 `rq3_inputs.py` 로 만들었다. 빼지는 않았다 — 고르는 건 RQ3 담당이다.

| 묶음 | 내용 |
|---|---|
| S | cutoff frame 1개의 시계열 feature 전부 |
| U | [관측 시작, cutoff] 의 평균·SD·최소·최대 (순서 없음) |
| T | cutoff 까지 끝난 이벤트 구간 duration, 변화량·기울기, 속도 peak 시각 |
| Q | cutoff 직전 1.2초(37 frame) 시계열 + mask |
| P | template 과 투구를 **둘 다 cutoff 까지 잘라** 다시 DTW 한 timing (전체 경로를 자른 것이 아님) |

cutoff 는 FS(4,517개)와 BR*(5,043개). P 의 template 은 기본이 전체 데이터(`all_data`)라 독립 평가용이 아니다.
**split 이 정해지면** 학습 game 목록으로 `python preprocessing/rq3_inputs.py config_gerrit_cole.yaml --template-ids <csv>` 를 돌려 `training_only` 결과를 쓴다.
(시험: game 절반으로 만든 template 의 P 값은 all_data 와 상관 0.97~0.999.) 이벤트 자체는 전체 클립으로 찾았으므로 **회고적(retrospective) pre-release** 설정이다.

### 6-8. 데이터 계보 검증 (A6)

`verify_lineage.py` 로 16개 game 의 32개 투구를 원본 파일 → 정제 → 정규화 → 정렬 → feature 까지 실제로 따라가고, 거꾸로 정렬 지점 → 원본 frame 까지 확인했다.
원본 hash, 재표집 frame·좌표, timestamp, 정규화 좌표 재계산, 이벤트 시각, 경로 규칙, 정렬 feature, time map, 역방향 frame 대응, feature 재계산 — **11개 항목 모두 통과.**
DTW path 의 의미도 고정했다: `path[k]` = template k 번째 지점에 대응한 그 투구 `pose` 배열의 행 번호 (frame_keep 밖까지 포함한 전체 배열 기준).

### 6-9. 이전 run 과 비교 (회귀 확인)

같은 keypoint·같은 설정이라 선별, 이벤트, 보정 전 정규화 좌표(`A_uncal`)는 직전 run 과 **완전히 같다** (차이 0). 예전 시계열 feature 74개도 이름만 바뀌고 값은 같았다.

### 6-10. affine 버전에서 달라진 것 (2026-11-07)

보정 없는 run(`gerrit_cole_v2`)과 비교: 선별(`s1_selection.csv`), 정제(`clean/`), 이벤트(`s4_events.csv`)는 파일이 완전히 같다. 단계 3 에서 affine 이 들어가면서 그 뒤가 모두 바뀌었다.
- 좌표 feature: `features_scalar.csv` 숫자 열 278개 중 265개가 바뀜 (이벤트 간 시간 등 13개는 그대로). 예: FS 시점 앞무릎 각도 차이 중앙값 1.6° (투구 간 SD 9.0°), BR* 시점 팔꿈치 각도 3.3° (SD 42°).
- DBA template·경로, phase label, RQ3 입력도 보정 좌표로 다시 만들었다. 수치는 6-4~6-6 과 D03·D04·D07 에 갱신했다.
- 계보 왕복 검증 11개 항목 모두 통과 (정규화 좌표 재계산에 경기 affine 까지 포함).
- 새 파일: `s3_game_calibration.csv` (경기별 변환), `s3_validation.csv`·`s3_method_score.json` (검증). `pose.npz` 에 `A_uncal`, `affine`, `affine_applied` 추가.

---

## 7. 데이터 사용법

```python
import sys; sys.path.insert(0, "preprocessing")                          # 프로젝트 폴더에서 실행할 때
import numpy as np, pandas as pd
import ts_common as tc
R = "data/runs/gerrit_cole_v2_affine"
pose = tc.load_pose(f"{R}/pose.npz")                                   # {video_id: {"A": (T,12,2) 보정 좌표, "A_uncal": 보정 전, "affine", "affine_applied", ...}}
X, names, extra = tc.load_features_ts(f"{R}/features/features_ts.npz")  # 원래 시간축 시계열 feature (96개)
z = np.load(f"{R}/features/features_ts.npz")                            # valid_mask, interp_mask, timestamps_sec 도 같은 순서로 이어 붙임
al, names = tc.load_aligned(f"{R}/features/features_aligned_dba.npz")   # {pitcher_id: (video_ids, (n, 77, 96))}
tmap = np.load(f"{R}/features/features_aligned_dba.npz")["time_at_template"]   # time map (이어 붙임, 초)
sc = pd.read_csv(f"{R}/features/features_scalar.csv")                  # 투구당 1행
dic = pd.read_csv(f"{R}/features/feature_dictionary.csv")              # registry
lab = pd.read_csv("data/labels/labels_context.csv")                    # zone·판정·볼카운트 (pose 와 분리)
S = pd.read_csv(f"{R}/features/rq3_inputs/all_data/cutoff_br/S.csv")   # RQ3 입력 예시
```
관절 순서는 `skeletons.ROLE_JOINTS`. 이름 대응은 `docs/mapping_tables.md`.

**기본 필터 권장**
- RQ1·RQ2 시점별 분석: `analysis_set == "main_FF_2022_23"` & `dtw_ok`
- game 구분·split: `game_id` (= game_pk). 투구 단위: `pitch_uid`
- RQ3 입력: `rq3_inputs/` 의 S/U/T/Q. P 와 전체 클립 DTW feature 는 registry 의 `alignment_scope`, `fit_scope` 를 보고 고른다
- label 은 `video_id` 로 merge. zone 에서 나온 값은 feature 로 넣지 않는다

---

## 8. 알려진 한계

1. **카메라 보정은 적용했지만 검증을 통과하지 못했다 (D01).** 경기 단위 affine S 가 보정에 쓰지 않은 시점의 경기 간 차이를 +45% 키웠다. game 간 차이에 카메라와 실제 동작 차이가 섞여 있다. `A_uncal` 로 민감도를 확인하고 분석 설계로도 통제한다. 452 투구는 보정되지 않았다.
2. **BR\* 는 손목 속도 proxy 다.** 추출본 release 필드가 비어 있어 검증하지 못했다. 이벤트는 전체 클립으로 찾는다 (RQ3 는 retrospective).
3. **측정 정확도는 검증하지 않았다.** confidence, noise floor, 겉보기 뼈 길이 변동은 품질 지표일 뿐 정확도가 아니다.
4. **30fps 해상도:** 이벤트 ±33 ms. FS→BR* 같은 짧은 구간은 해상도에 민감하다 (60fps 로 다시 잡으면 30fps 값과 상관 0.38, D07). 탐색적으로만 쓴다.
5. **template 은 짧은 클립 길이(77)를 물려받았고**, 경로에 0-step 이 많다 (D03).
6. **정렬법에 민감한 결과가 있다** (D04): 앞무릎 각도·손목 가로 위치의 phase 순위, 앞무릎·몸통의 분산 곡선 모양 (어떤 feature 가 민감한지는 좌표 보정 여부에 따라서도 바뀜).
7. **미분 feature 는 평활에 민감하다** (D07).
8. **label 표본 한계:** 타자가 치지 않은 투구만, 바깥 zone 64%, 볼카운트 32% 결측, 주자·점수 없음.
9. **원본 추출 구간 문제:** 다리 들기 앞이 잘린 영상이 많다 (v2 추출본은 구간이 더 길 수 있으나 이번에는 v1 유지, D05).
10. **카메라 시점 전제:** 중견수 쪽(투수 뒤) 카메라. 회전 타이밍 부호(`stage8.rotation_cross`)는 시점이 바뀌면 다시 확인.
11. **release 프레임 값은 프레임 위치에 민감하다** (5절).

## 9. 다음 단계 (담당별)

- **준호 (남은 것):** 보정 결과(검증 미달)를 리더와 공유. 필요하면 학습 game 만으로 affine template 을 맞추는 RQ3 용 변형 구현. 창민의 split 이 정해지면 `rq3_inputs.py --template-ids` 로 training_only 입력 생성.
  필요하면 나중 후보(G07, G08, T05) 추가.
- **창민 (관문):** `data/labels/label_audit_by_game.csv` 로 game 별 13-zone 분포를 보고 `game_pk` 기준 held-out game 을 먼저 고정 (RQ2 탐색 전).
- **지혜 (RQ1·RQ2):** 정렬축 시점별 분산을 game 동일 비중으로. 템포는 `d_*_ms` 중심, time map 은 보조.
  정렬법 강건성은 `compare_alignment.py` 로 같은 분석을 반복. 협응(T08)은 가설을 정한 뒤.
- **창민 (RQ3):** S → U → T → Q 비교, context-only 는 `labels_context.csv` 의 볼카운트·stand·inning (결측 주의).

## 10. 참고 문헌

- Osawa et al. (2025). Automated Classification of Baseball Pitching Phases Using Machine Learning and AI-Based Posture Estimation.
- Dobos et al. (2025). Validation of pitchAI Markerless Motion Capture Using Marker-Based 3D Motion Capture.
- Kim, Moon, Woo (2025). Outcome-Based Comparison of Representative Pitching Motions Using Deep Learning–Based 3D Skeleton Sequences. 한국컴퓨터정보학회논문지 30(5), 79–87.
- Petitjean, Ketterlin, Gançarski (2011). A global averaging method for dynamic time warping, with applications to clustering. Pattern Recognition 44(3), 678–693.
- Glanzer et al. (2021); Kusafuka et al. (2020) — 설계 문서 참고 문헌 (feature 근거의 간접 연결).
