# 인수인계 — FMPT 전처리 · feature engineering 작업 방식 (전처리 담당 염준호, 2026-12-07)

새 세션에서 이 문서를 먼저 읽는다. **어떻게 하는지**(파이프라인 · 폴더 정리 · 문서 작성)를 적었다.
결과 묶음별 내용은 각 인수인계 문서를 본다:
- Darvish v9: `handoff_fmpt_darvish_v9_ko.md`
- Darvish ST vs SL: `handoff_fmpt_darvish_v10_st_vs_sl_ko.md`
- Cueto v2: `handoff_fmpt_cueto_v2_ko.md`

AI용 영어판: `handoff_fmpt_workflow_ai_en.md`

## 0. 새 세션 시작할 때

- 작업 공간은 비어 있을 가능성이 큼. 최종본은 PC 에 있음:
  - `바탕 화면\다르빗슈\fmpt_darvish_v10_st_vs_sl\`
  - `바탕 화면\johnny_cueto\fmpt_cueto_v2\`
  - 예전 것: `바탕 화면\다르빗\fmpt_darvish_v9\` (예전 PC)
- PC 폴더 하나가 곧 프로젝트 폴더(`data/ docs/ preprocessing/`)이므로, 같은 구조로 작업 공간에 가져오면 된다.
- 가져온 뒤 할 일:
  - 환경 파일(`darvish_v9_env.sh` / `cueto_env.sh`)은 `preprocessing/` 에 들어 있음 → 실행 스크립트가 읽는 `dummy/` 로 옮긴다.
  - 실행 스크립트가 v8 · v9 결과 폴더의 작은 파일 3개를 읽는다: `fmpt_c9_registry_extras.csv`, `fml_prior_test_games_darvish.csv`, `reader_example.py`. 같은 파일이 최신 결과 묶음 안에도 있으니 거기서 복사.
  - **PC 에는 `runs/<run>/clean/` 을 안 넣었다** (용량). 새 구종 조합으로 feature bank 를 다시 만들려면 원본 keypoint 로 단계 2 부터 다시 돌려야 함. 단계 1 · 2 · 4 · 3 은 결과가 매번 같으니 `s4_events.csv` 가 같은지 확인.
- 작업 공간은 인터넷이 막혀 있음 (pip 불가, MLB · Savant 접속 불가). parquet 는 `preprocessing/minipq.py` 로 읽는다.

## 1. 지켜야 할 규칙

- 폴더: 문서 `docs/` · 데이터 `data/` · 코드 `preprocessing/` · 임시 `dummy/`.
- **기존 파일 수정 · 삭제는 반드시 사용자 확인 후.** 새 파일은 괜찮다. 결과 폴더는 덮어쓰지 않고 새 버전 이름으로 만든다.
- commit · push 하지 않는다.
- 답은 한국어로 짧게, 용어 · 코드는 영어 그대로.
- 문서는 사람용 한국어(`_ko`)와 AI용 영어(`_ai_en`)를 한 쌍으로 만든다.
- **원본 노션은 고치지 않는다.** 추가할 내용은 위치와 내용을 먼저 보여주고 승인 후에만 넣는다.
- 최종 결과는 PC 폴더에 **압축하지 말고 폴더로** 넣는다.
- FML 결과는 건드리지 않는다.

## 2. 파이프라인 원칙 (FML 과 다른 이유)

**핵심 이유:** FMPT 정답(구종)은 동작에 묻어 있다. 그래서 test 경기 정보나 정답 정보가 전처리에 섞이면 안 된다.

**처리 단계**
- 단계 1 · 2 · 4 · 3 만 쓴다 (`run_pipeline.py --only 1 2 4 3`).
- 5–8 은 전체 데이터로 기준 · DBA · 요약을 만들기 때문에 쓰지 않는다.

**구간과 feature**
- 구간은 PKH→FS 만 쓴다. PKH→BR* 직전 구간은 비교용으로만 넘긴다.
- feature 는 C9 (각도 8개 + 손목–골반 거리)이고, 평활화하지 않는다.
- 블록 구성:

  | 블록 | 내용 |
  |---|---|
  | M1 | PKH 시점 값 |
  | M2 | FS 시점 값 |
  | M3 | FS−PKH 변화량 |
  | M4 | 32점 선형 구간 (진행 비율 축 시계열) |
  | M5 | 실제 시간 |
  | U | 32점 요약 (순서 없음) |
  | M0b | 경기 상황 |

**기준값**
- 정상 범위와 feature QC 는 **train 경기만** 보고 정한다.
- FS 조기 검출 규칙은 **고정**이며 다시 맞추지 않는다: FS→BR* 60–282.057 ms, 발목 높이 < 0.10 (Darvish v6 에서 잠근 값).
- 누수 점검: FS 이후 프레임을 지워도 값이 같아야 한다. 이와 함께 roundtrip 32/32 와 메인 NaN 0 을 확인한다.

**split**
- 경기 단위로 나누고, `game_pk` 가 필수다.
- 과거 FML test 경기는 뺀다.
- Darvish = 창민님 split v2 − 15경기.
- Cueto = 같은 규칙으로 우리가 만든 임시 split (창민님 확인 전).

**정답 y**
- 정답은 언제나 `uid_order.csv` 의 `class_id` 를 쓴다. 실행 때 앞에 쓴 구종이 0, 뒤에 쓴 구종이 1이다.

## 3. 실행 방법

### A. 있는 run 에서 새 구종 조합 (제일 흔함)

```
bash preprocessing/fmpt_v11_run_darvish.sh ST SL fmpt_c9_stsl_v1 yu_darvish_fmpt_v10_st_vs_sl
bash preprocessing/fmpt_v11_run_comparison.sh FF SI fmpt_c9_ffsi_v1 johnny_cueto_fmpt_v2_ff_vs_si   # Cueto
```

- 스크립트 하나가 bank → FS 규칙 → 결과 묶음 1차 → 점검 → 2차 → 행렬 → feature QC → 경기 상황 → 정리까지 다 돈다.
- 새 구종 코드(예: FC)를 처음 쓰면 두 파일에 한 줄씩 추가가 필요하다:
  - 설명 문구: `fmpt_contract_extras_v11.py`
  - 표기 이름: `fmpt_v11_finalize.py`
  - 둘 다 기존 파일 수정이니 확인부터 받는다.
- 결과 폴더가 이미 있으면 스크립트가 거부한다 → 실패본은 `dummy/` 로 옮기고 다시 돈다 (지우지 않음).
- 끝나면 다음을 한다:
  - `_pass1` 폴더를 `dummy/` 로 옮긴다.
  - 비교가 여러 개면 맨 위에 `pitch_table_all.csv` · `counts_by_comparison.csv` 를 만든다.
  - **같은 구종 행이 이전 비교와 완전히 같은지** 확인한다.

### B. 새 투수 (Cueto 가 본보기)

1. 추출본의 manifest · keypoints 를 `data/raw_<투수>/` 에 넣는다. `manifest_ids` 는 `manifest_ids_cueto_v1.csv` 와 같은 열로 만들고, `game_pk` 를 확인한다.
2. 경기 상황 표를 만든다: `fmpt_pbp_to_pitch_feed.py` (추출본에 보존된 MLB 경기 기록에서 생성).
3. config 는 `config_johnny_cueto_fmpt_r2.yaml` 을 복사해 이름 · 경로 · 분석 세트만 바꾼다.
4. r1 (전체 경기 기준)을 돌린 뒤 임시 split 을 만든다 (`fmpt_build_split_provisional.py`). 창민님 split 이 오면 `fmpt_split_check.py` 로 맞춰 본다.
5. r2 (train 경기 기준)를 돌리고, 환경 파일을 복사해 고친 다음 A 를 실행한다.

### C. 새 split 이 오면
- 정상 범위가 train 경기 기준이라 **단계 4 부터 다시** 돌리고, 숫자를 전후로 비교한다.

### D. 코드를 고치거나 일반화하면
- 기존 비교를 `dummy/` 에 다시 돌려 결과 묶음과 비교한다. 문구 · 경로 말고 다른 것이 달라지면 안 된다.
- 기존 스크립트(`_v9`, `_v10` 등)는 그대로 두고 새 버전 복사본(`_v12`)에 고친다.

## 4. 폴더 정리 방식

**작업 공간**

| 내용 | 위치 |
|---|---|
| run | `data/runs/` |
| feature bank | `data/features_fmpt/<run>/<bank>/` |
| split | `data/split/` · `data/split_check/` |
| 점검 중간본 | `data/qc/contract_*` |
| 결과 묶음 | `data/delivery/<이름>/` |
| 로그 · 1차본 · 실패본 | `dummy/` |

**결과 묶음**
- 이름은 `<투수>_fmpt_v<N>[_<c0>_vs_<c1>]` 형식이다.
- 비교가 여러 개면 비교별 하위 폴더(`ff_vs_sl/` …)를 두고, 맨 위에 README · 전체 표 · 인수인계 문서 · 팀 브리핑을 둔다.
- 비교 폴더 하나의 구성:

  | 위치 | 내용 |
  |---|---|
  | 맨 위 | `pitch_table.csv` 외 표 |
  | `contract/` | 행렬 · `uid_order` · registry · 예시 코드 |
  | `features/` | feature 파일 |
  | `qc/` | 점검 결과 |

**PC 폴더** (결과마다 새 폴더 `fmpt_<투수>_v<N>…`)
- 결과 묶음
- run 중간 결과 (`pose.npz`, s1–s4 표 · 로그)
- split 폴더
- 메타 파일 (keypoint 원본은 팀이 같은 것을 받았으니 제외)
- 문서 (인수인계 쌍 + 팀 브리핑)
- 전체 전처리 코드 · 설정 · 환경 파일

**PC 로 옮길 때**
- 한 번에 50개 이하로 나눠 올린다.
- 25 MB 넘는 파일은 따로 보낸 뒤 넣는다.
- 다 넣은 뒤 개수를 대조한다.
- 옛 버전 삭제는 확인 받고 한다.

## 5. 문서 작성 방식

**결과 묶음마다 3종**
1. `README_ko.md` (결과 폴더 맨 위, 분석 담당이 처음 읽는 것)
2. 인수인계 `handoff_<주제>_ko.md` + `_ai_en.md` (결과 폴더와 `docs/` 에 같이)
3. 팀 브리핑 `briefing_<주제>_team_ko.md` (팀에 그대로 붙여 넣을 요점 목록)

**README 순서**
- 제목: `# <투수> FMPT v<N> — <비교> (전처리 담당 염준호, 날짜)`
- 이전 버전과의 관계 한 줄
- class_id 한 줄
- `## 1. 한눈에`:
  - 메인 · 같은 시즌 · 같은 경기 × train/val/test 수량 표
  - feature QC keep · flag
  - 점검 결과 (누수 0 · NaN 0 · roundtrip 32/32)
- `## 2. 만든 방법`: run · bank · split · 고정 기준 · 실행 명령 그대로
- `## 3. ⚠️ 위험`: 번호를 매기고, 숫자와 "그래서 무엇을 같이 볼지"(어떤 `include_*` 세트, 신뢰구간)를 함께 적음
- 필요하면 `분석 전에 꼭 볼 것`: 비교별 y, split 세부, 시계열 읽는 법, FML 과 다른 점 표 (이유 포함)

**문체**
- 짧은 문장과 표를 쓴다.
- 열 · 파일 · 용어는 영어 그대로 둔다.
- 두 구종 숫자는 `·` 로 class_id 순서대로 적는다.
- 모든 주장에 숫자와 근거 파일을 붙인다.
- AI용 문서는 경로 · 명령 · 수치 위주의 영어로 짧게 쓴다.

**고치거나 노션에 올릴 때**
- 이미 낸 문서를 고칠 때는 확인을 받은 뒤 사본 전부(결과 폴더 · `docs/` · PC)를 같이 고친다.
- 노션에 올릴 글은 `docs/` 에 초안으로 두고, 위치 · 내용 승인 후 올린다.

## 6. 늘 조심할 점

- **발목 높이 기준에서 SL 이 많이 빠짐** (Darvish SL 47% · ST 34%). 메인과 `include_sens_no_height` 를 같이 보고하게 한다 (v9 FF vs SL 도 같음).
- **시즌:** Darvish SL 은 2019–23 에만 있다. SL 이 들어간 비교는 같은 시즌 세트가 메인이다.
- **test 가 작다:** 성능 차이는 경기 단위 신뢰구간과 함께 본다.
- **추출 시기:** Darvish ST(11/23) · SL(11/26) 은 따로 추출했다 (같은 설정, 품질 차이 없음 확인).
- **Cueto:** 403 으로 3,013개를 추출하지 못했다. 재추출되면 단계 1 부터 다시 돈다. FS 상한을 고정값으로 쓴 이유는 다시 맞추면 645 ms 라는 말이 안 되는 값이 나와서다.

## 7. 남은 일 (12/7 기준)

1. 창민님의 Cueto 임시 split 확인과 Darvish SL 고려 재분할을 기다린다. 오면 C 방식으로 다시 돈다.
2. 403 영상 재추출 (Cueto · Samardzija).
3. v10 ST vs SL 위험 1(추출 시기)을 "확인 완료" 수준으로 낮출지 사용자 결정 대기. 바꾸면 문서 3개와 PC 사본을 같이 고친다.
4. v9 FF vs SL 위험 문서에 발목 기준 내용을 추가할지 제안해 둔 상태.
5. 예전 PC 의 `쿠에토\fmpt_cueto_v1` 은 접근이 안 돼 삭제하지 못했다.
