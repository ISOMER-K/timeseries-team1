# 인수인계: FMPT 전처리 담당 업무 (2026-11-25)

새 작업 공간에서 이어서 하기 위한 문서다. AI agent 에게는 `handoff_fmpt_role_ai_en.md` 를 같이 준다.
**어제(11/24) 만든 `handoff_session_*.md` 는 이 문서로 대체한다** (구종이 FF–SI → FF–SL → FF–ST 로 바뀜).

## 1. 지켜야 할 규칙

- 폴더: 문서 `docs/`, 데이터 `data/`, 코드 `preprocessing/`, 확인용 임시 파일 `dummy/`.
- 기존 파일을 수정 · 삭제할 때는 반드시 담당자(나) 확인을 받는다. 새 파일 만들기는 괜찮다.
- 답변 · 문서는 한국어로 쉽고 짧게. 용어 · 코드는 영어 그대로.
- 인수인계 문서는 인간용(한국어) · AI용(영어) 두 개로 나눈다.
- 문서에는 팀원 실명 대신 역할명. 그림 글자는 영어.
- 기존 FML 결과는 건드리지 않는다. FMPT 결과는 새 경로 · version 으로 저장.
- **Notion 규칙** (`AI 협업 규칙`): 작업 시작 전에 Notion AI 작업 로그에 소유 팀원 / Agent / 작업 ID / 범위 / 입력 version 을 먼저 적는다.
  끝나면 같은 기록을 갱신하고, "코드 구현 현황과 인수인계" 에서 내 부분만 고친다. 긴 로그는 붙이지 말고 저장 위치 · version 만.

## 2. 연구 개요 (역할분담 설명 11/24 갱신본 + Notion)

- FMPT: 같은 투수의 **직구(FF) vs 슬라이더** 동작 차이를 보고, 처음 보는 경기의 구종을 맞힐 수 있는지 본다.
- 분석 구간은 **PKH(다리 최고점) → FS(앞발 착지)** 만. FS→BR 은 쓰지 않는다.
- RQ1 구종별 차이, RQ2 차이의 안정성, RQ3 입력 비교 (M0a 구종 비율, M0b 경기 상황, M1 FS 자세, M2 PKH+FS 자세, M3 +변화량, M4 +중간 궤적, M5 +걸린 시간, U 순서 없는 요약).
- 1차 결과 목표 11/29(일).
- Notion 작업 번호: T01 확보 현황 · identity → T09 추출 → T03 split(분할 담당) · T02 development FS/QC → T04 feature bank → T05–T08 분석 · 평가 · 보고서.

## 3. 오늘(11/25) 정해진 것

- **다르빗슈는 FF–ST 로 비교한다. ST(sweeper)를 슬라이더로 다룬다.** (사용자 결정)
  - 근거: 새 데이터셋 원천 label 에 SL 이 0개, 슬라이더 계열이 2016–2023 전 시즌 ST 로 분류됨.
  - Notion D-007 은 "SL/ST 임의로 합치지 않음" 이라 **결정 기록(D-008)을 남겨야 한다** (초안: `docs/fmpt_drafts_ko.md`).
  - 원본 label 열은 그대로 두고 `pitch_class` 열(FF / SL)을 따로 만든다.

## 4. 새 다르빗슈 데이터

- 위치: `C:\Users\duawn\OneDrive\바탕 화면\Darvish\mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123\` (데이터셋 제작: 분할 담당)
- 투구 5,828개, keypoint 5,700개 추출됨. 상태 `needs_review` 5,701 · `failed` 127.

| 구종 | 전체 | 60fps | 30fps |
|---|---|---|---|
| FF | 2,443 | 1,470 | 908 |
| **ST** | **1,618** | 1,081 | 487 |
| SI | 1,156 | 732 | 411 |
| FC | 611 | 331 | 280 |
| SL | 0 | – | – |

(60fps 에 59fps 포함. ST 시즌별: 2016 124 · 2017 363 · 2018 73 · 2019 237 · 2020 92 · 2021 312 · 2022 205 · 2023 212)

### ⚠️ 경기 번호(`game_pk`)가 없다
- Notion 규칙: **검증된 `game_pk` 만 쓴다. 날짜로 대신 쓰면 안 된다.**
- `catalog/*.parquet` 6개를 모두 확인했다: `game_pk` · 타석 · 투구 번호 · **볼카운트 · 이닝 · 팀** 전부 비어 있다.
  `joins.parquet` 의 Statcast 연결 상태가 전부 `not_requested`. 원천은 PickleBot (날짜 · 구종 · `play_id` 만 있음).
- 해결:
  1. **(추천) 분할 담당에게 Statcast 연결을 켜서 메타데이터만 다시 만들어 달라고 요청.** 영상 · keypoint 재추출은 필요 없다.
     볼카운트 등 경기 상황도 같이 채워져야 **M0b 를 할 수 있다** (요청 메시지 초안: `docs/fmpt_drafts_ko.md`).
  2. (대안) 날짜 183일 + 소속 팀으로 MLB 일정에서 `game_pk` 를 찾아 검증. 경기 상황은 안 채워짐.
- parquet 은 작업 공간에 pyarrow 가 없어서 직접 만든 `preprocessing/minipq.py` 로 읽었다.

## 5. 내 담당 업무와 상태

| 번호 | 할 일 | 상태 |
|---|---|---|
| T01 | identity 점검(투구–영상–경기–구종 연결, 중복 · 결측 · 충돌) | 메타데이터 확인만 함. **`game_pk` 없음** |
| T01 | 확보 수량표 (구종 × 경기 × fps × 시즌, QC 전후, 두 구종이 같이 있는 경기) | 원본 수량만. 전처리 후 수량은 아직 |
| T01 | 구종과 섞인 요인 (fps · 시즌 · 카메라가 구종별로 다른지) | 아직 |
| T01 | Cole · Ohtani 의 FF/SL 데이터 확인 | **팀에 물어봐야 함** (기존 데이터엔 SL 없음) |
| T09 | SL 추출 | 다르빗슈는 해당 없음 (ST 추출 완료) |
| T03 | 분할 담당에게 투구 목록 · `game_pk` · 과거 FML 경기 목록 전달 | `game_pk` 대기 |
| – | 전처리 실행 (기존 파이프라인, 결과 이름 `yu_darvish_fmpt_v1`) | **keypoint zip 대기** |
| T02 | FS 조기 검출: 학습 경기에서 FF · ST 비율 비교, 제외 기준 확정 | split 대기 (미리 보기는 전처리 후 가능) |
| T04 | Feature bank 생성 + 정의서(registry) + 누수 자동 점검 | 아직 (코드는 먼저 만들 수 있음) |
| T04 | Feature 검증 (학습 경기만) | split 대기 |
| – | 인수인계 · Notion 로그 · D-008 | 초안만 |

## 6. 만들 Feature (Notion 기준)

- **C9**: projected 관절 각도 8개(`throw/glove_elbow_angle`, `throw/glove_shoulder_angle`, `back/lead_hip_angle`, `back/lead_knee_angle`) + `throw_wrist_pelvis_dist`.
  기존 파이프라인에 모두 있다. 과거 RQ1 의 9개와 같다고 가정하지 않는다.
- 자세 값은 **smoothing 안 한 값**이 기본 (`features_ts_nosmooth.npz` 쪽), smoothing 값은 비교용.

| 블록 | 내용 | 모델 |
|---|---|---|
| Key pose | C9 @PKH, @FS | M1, M2 |
| Delta | FS − PKH | M3 |
| Shape | PKH→FS **32점** linear phase 궤적 + mask | M4 |
| Timing | 원래 timestamp 로 계산한 PKH→FS 초 | M5 |
| Summary | 같은 프레임의 mean · SD · min · max | U |

- 정의서 필수 열: feature_id, 정의/수식, 관절, 단위, 좌표계, 시간축, 계산 구간, available_at, mask, fit scope, QC, 채택/제외 이유, version.
- 누수 점검: FS 이후 프레임을 지워도 값이 같아야 한다.
- 정렬 reference 는 학습 경기에서, 구종과 무관하게 고른 공통 기준만. 전체 데이터 DBA(s7) · 구종별 reference 는 쓰지 않는다.
- 원본 17관절 x/y/confidence · timestamp · frame index 와 정제본 연결을 유지한다.

## 7. 전처리 실행 방법

1. 새 프로젝트 폴더(예: `TimeSeriesProject_darvish_fmpt/`)에 `preprocessing/pipeline_v2/` 의 코드를 `preprocessing/` 로 복사.
2. 데이터셋에서 `raw/manifest.csv` → `data/raw/`, `raw/keypoints/` → `data/raw/keypoints/`, `metadata/candidate_manifest.csv` 와 `configs/*.json` → `data/raw/meta_v2/`.
3. `config_yu_darvish.yaml` 을 복사해 `config_yu_darvish_fmpt.yaml` 로: `name: yu_darvish_fmpt_v1`, 분석 세트를 FF+ST 60fps(메인) / 30fps(보조)로.
4. `python preprocessing/prepare_inputs_v2.py` → `python preprocessing/run_pipeline.py config_yu_darvish_fmpt.yaml`.
5. 수량 점검은 `preprocessing/fmpt_cohort_audit.py` (`RUNS` 경로와 `TYPES = ["FF", "ST"]` 수정).

주의: 현재 파이프라인은 PKH→BR 이 정상인 투구만 정규화한다(`s4_events.py` 의 `step3_target`). BR 실패 투구를 살리려면 이 줄을 고쳐야 하고, 기존 파일 수정이라 확인이 필요하다.

## 8. 아직 정해야 할 것

1. keypoint 폴더 zip 압축 (5,700개 파일이라 그대로는 못 옮김)
2. `game_pk`: 분할 담당 재생성 요청 vs 날짜로 찾기
3. FS 처리: (추천) 제외 기준을 표시해서 먼저 넘기고, 규칙 수정은 민감도 분석용
4. BR 실패 투구 살릴지 (`s4_events.py` 수정)
5. 60fps 전 시즌 메인 · 30fps 보조로 할지
6. D-008 을 Notion 에 누가 올릴지
7. Cole · Ohtani 슬라이더 데이터 여부

## 9. 이 묶음의 파일

| 파일 | 내용 |
|---|---|
| `docs/handoff_fmpt_role_ko.md`, `_ai_en.md` | 이 문서 |
| `docs/fmpt_drafts_ko.md` | D-008 결정 기록 초안, Notion 로그 초안, 분할 담당 요청 메시지 초안 |
| `docs/handoff_issues_ohtani_darvish_*.md`, `results_*_ko.md` | 기존 Ohtani · Darvish 결과와 알려진 문제 (FS 조기 검출 등) |
| `docs/handoff_session_*.md` | 11/24 인수인계 (과거 참고) |
| `preprocessing/pipeline_v2/` | 최종 v2 파이프라인 코드 사본 |
| `preprocessing/fmpt_cohort_audit.py` | 단계별 구종 수량 · 연결 점검 · 구종별 FS 오류 비율 |
| `preprocessing/minipq.py` | pyarrow 없이 parquet 읽기 (`from minipq import read`) |
| `data/cohort/` | **11/24 FF–SI 기준** 수량표 · 연결표 (과거 참고, 날짜 표시해 보존) |
