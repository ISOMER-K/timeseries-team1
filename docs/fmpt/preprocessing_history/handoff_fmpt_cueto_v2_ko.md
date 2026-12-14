# 인수인계 — Cueto FMPT v2: FF vs SL · FF vs SI · SL vs SI (2026-12-07)

## 무엇을 했나
- 쿠에토 추출 성공 데이터로 비교 3개를 만들었다. 결과: `data/delivery/johnny_cueto_fmpt_v2/` (README_ko.md 부터).
  - `ff_vs_sl/` = v1 그대로 (파일 101개 모두 같음)
  - `ff_vs_si/` · `sl_vs_si/` = 새로 만듦, 같은 파이프라인 · 같은 기준
- 한 비교를 끝까지 돌리는 스크립트: `preprocessing/fmpt_v11_run_comparison.sh <구종0> <구종1> <bank 이름> <결과 이름>`.
  이 스크립트로 FF vs SL 을 다시 돌려 v1 과 행렬 · 값이 똑같은 것을 확인했다 (재현 결과는 `dummy/cueto_v2_pass1/`).

## 바뀐 코드 (원본은 안 고침, 새 파일)
- `_v11` 복사본: plan_contract · variants · context_confound · assemble_basic · contract_extras · finalize — class 이름을 환경변수 `FMPT_CLASSES` 로 받음 (기본 FF,SL 이면 결과 같음).
- `fmpt_delivery_package_v11.py`: 임시 split 에 없는 경기 투구를 `no_split` 단계로 메인에서 뺌. 해당 투구는 SI 8개 (3경기, 2016–17) 뿐.

## 숫자 (메인)
| | FF vs SL | FF vs SI | SL vs SI |
|---|---|---|---|
| 메인 | 206 · 217 | 206 · 144 | 217 · 144 |
| 경기 (두 구종) | 128 (77) | 121 (59) | 122 (67) |
| feature QC keep · flag | 60 · 13 | 57 · 16 | 58 · 15 |

점검: 세 비교 모두 누수 0 · NaN 0 · roundtrip 32/32. 같은 구종 행은 세 비교에서 완전히 같음.

## 주의 · 남은 일
- 임시 split (FF·SL 기준, 분할 담당 미확인) 을 그대로 썼다. SI 도 고르게 나뉨 (91 / 27 / 26).
- test 가 구종당 26–32 개 (val 27–36) 로 작음 → RQ3 성능 차이는 경기 단위 bootstrap 등 신뢰구간과 함께 보고, 작은 차이로 결론 내지 않기.
- FS 조기 제외 비율: FF 46% · SI 38% · SL 35% (FS 상한 282 ms 고정 영향).
- SI 는 우타자 상대가 67% (FF · SL 46–48%) — 경기 상황 해석 때 고려.
- v1 과 같은 미결: 과거 FML 노출 목록 없음, FS 영상 판독 안 함, PKH 미검출 16%, 403 실패분 재추출 시 처음부터 다시.
- 결과 묶음 안 `run_metadata.json` 등의 경로는 만들 때 폴더 이름 기준.

## 분석 전에 꼭 볼 것 (12/7 추가)

### 1. y (class_id) 는 비교마다 다름
- `ff_vs_sl` FF 0 · SL 1 / `ff_vs_si` FF 0 · SI 1 / `sl_vs_si` SL 0 · SI 1. 항상 `uid_order.csv` 의 `class_id` · `pitch_class` 로 확인.

### 2. split 세부
- 임시 split 은 Darvish split v2 와 같은 규칙(경기 단위, 시즌별 val · test 15%, FF·SL 개수 균형, 후보 10,000 · seed 20261126)으로 전처리 담당이 만든 것. 분할 담당(창민) 확인 전.
- **SI 는 균형 계산에 안 들어감** (v1 FF vs SL 때 만든 split 재사용). 결과적으로 SI 도 91 / 27 / 26 으로 나뉘었지만 맞춘 것은 아님.
- FF·SL 이 없는 3경기는 split 밖 → 그 경기 SI 8개는 `no_split` 으로 메인 제외.
- 창민님이 Darvish 에서 "SL 을 고려해 split 다시" 를 제안 (12/1). 쿠에토 임시 split 은 그 전에 만든 것. **새 split 이 오면 정상 범위가 train 경기 기준이라 단계 4 부터 다시 돌림** (`fmpt_v11_run_comparison.sh` 로 비교당 1분 미만).

### 3. 시계열로 읽는 법
- 32점 = 투구마다 PKH→FS 구간을 진행 비율(0 … 100%)로 32등분해 C9 관절값을 찍은 것. 시간 순서는 유지, 실제 초 대신 진행 비율 축.
- 같은 비율로 늘리고 줄이므로 구간 안의 빠르기 차이는 흐려짐 → 전체 길이는 M5 `timing` 으로 따로 넣음.
- 모델 입력: **M4 · M5 = 시계열 입력** (행렬에선 시점 0 의 9개, 시점 1 의 9개 … 순으로 펼침). M1 · M2 · M3 = 특정 시점 값 · 변화량 (스냅샷). U = 32점 평균 · SD · 최소 · 최대 (순서 없음).
  "시계열이라서 의미가 있나" 는 M4 · M5 vs M3 · U 비교로 본다.
- 함께 넘긴 다른 시간축: `features/fmpt_c9_framewise.npz` (원래 timestamp, 투구마다 길이 다름), `fmpt_c9_shape_abs_time.npz` (절대 시간), `fmpt_c9_shape_dtw.npz` (train 기준 DTW, 비교용).

### 4. 게릿 콜 FML 과 다른 점 · 이유
공통 이유: FML 정답(공 위치)은 동작 밖 정보라 전체 데이터로 feature 를 만들어도 새는 길이 적었지만, FMPT 정답(구종)은 동작에 묻어 있어 test 경기 · 정답 정보가 전처리에 섞이지 않게 해야 함.

| 항목 | FML (Cole v2) | FMPT | 이유 |
|---|---|---|---|
| 질문 · 구종 | 직구 공 위치 | 두 구종 구별 | FMPT 계획 (같은 투수의 구종별 동작 차이, 처음 보는 경기 예측) |
| 실행 단계 | 1–8 전부 | 1 · 2 · 4 · 3 + FMPT feature | 1–4 는 투구 하나씩 처리라 그대로. 5–8 은 전체 데이터(test · 두 구종 포함)로 기준 · 정렬 · 요약 → 제외 |
| 정상 범위 · 기준 | 전체 데이터 | train 경기만 | test 분포가 어떤 투구를 남길지에 영향 주지 않게 |
| 정렬 | 전체 DBA | 투구별 32점 선형 (DTW 는 train 기준 비교용) | DBA 평균 궤적에 test · 두 구종이 섞임 |
| feature | 요약 261개, 평활화 | C9 9개 × (PKH · FS · 변화량 · 32점 · 시간), 평활화 안 함 | 계획 정의 · RQ1/RQ2 해석 쉬움. 평활화는 FS 이후 프레임을 FS 앞 값에 섞을 수 있음 |
| 시간 구간 | 시작 → BR | PKH → FS | "던지기 전 버릇" 이 질문. FS 이후 팔 동작은 구종이 직접 드러나 해석 불가 (PKH→BR* 판은 비교용) |
| FS 조기 검출 | 주의 표시만 | 고정 규칙으로 제외 (60–282 ms, 발목 높이) | FS 가 구간 끝점 → 틀리면 feature 전체가 틀림. 구종마다 비율이 달라 구종 차이로 오인 가능 |
| 누수 점검 | 계보 왕복 | + FS 이후 지워도 값 같음 | FS 이후 안 쓴다는 약속을 코드로 확인 |
| split | 팀 split | 경기 단위 + 과거 FML test 경기 제외 | 같은 경기 조건(카메라 등) 외우기 방지, 이미 결과 본 경기 제외 (콜 선례) |
| feature 검증 | main 전체, 정답 없이 | train 메인만 | feature 고르기도 모델링 일부 |
| 경기 ID | game_pk | game_pk 필수 | 경기 단위 split · MLB 공식 구종 대조 |
| 전달 형식 | feature 표 | M1–M5 · U 행렬 + uid_order + registry | 분석 담당 모두 같은 투구 · 순서 · 정의 (T04) |
