# FMPT 자료·코드 확인 기록

원본 자료 확인일: 2026-11-22 · 연구 범위 갱신일: 2026-11-24 · 소유 팀원: 김동후 · Agent: Codex · 작업 ID: KDH-Codex-FMPT-plan-20261122

이 기록은 계획의 근거와 미확인 사항을 분리한다. 큰 pose·feature NPZ의 전체 schema·수치를 실제 로드하거나 모델을 재학습한 기록이 아니다. 연구 흐름은 [설명서](FMPT_research_guide_20261122.md), 산출물 계약은 [에이전트 실행 지침](FMPT_agent_execution_plan_20261122.md)을 따른다.

## 0. 현재 연구 범위와 과거 자료의 구분

2026-11-24 사용자 결정으로 주 비교는 FF–SL(포심–슬라이더)로 변경됐다. 직구 계열과 변화구 계열의 차이가 더 큰 조합부터 비교하려는 선택이다. 아래 FF/SI 수량·표·source commit·기존 FML 결과는 11/22에 확인한 과거 자료로 보존하며 SL 수량이나 FF–SL 완료본을 뜻하지 않는다. SL metadata·영상·pose·QC 후 수량은 미확인으로, T01 확보 현황과 T09 필요한 SL 추출을 먼저 수행한다. SL/ST는 원천 정의를 확인하고 임의 합치지 않는다.

## 1. 확인 방법과 범위

- 로컬 checkout의 remote·branch·HEAD·작업 상태와 기존 설계 문서를 읽었다.
- 원본 checkout을 바꾸지 않고 별도 임시 bare repository에서 remote `cm`, `jihye`, `yjh` head와 파일 목록을 확인했다. 필요한 작은 보고서·코드만 읽었다. 이 임시 저장소는 팀 공유 경로나 reproducible data cache가 아니다.
- Google Drive connector로 새 공유 폴더의 개별 하위 폴더·파일 metadata를 확인하고 Markdown 보고서·handoff·작은 text log를 읽었다. 수백 MB NPZ나 수 GB ZIP은 이번 확인에서 다운로드·해제하지 않았다.
- Notion의 FMPT 설계와 AI 공용 작업 로그 구조를 읽었다. 본문 전체 대체나 다른 팀원의 기록 삭제를 수행하지 않는다.
- 원본 label CSV·NPZ를 join해 새로운 QC 후 class 수·mixed game 수를 재계산하는 일은 T01·T04에 남아 있다. 아래 수량은 읽은 원본 보고서/로그의 수량이다.

## 2. Git에서 찾은 최신 코드와 결과

Remote: [jhkim23/timeseries-team1](https://github.com/jhkim23/timeseries-team1). 확인한 head는 다음과 같다. Branch는 이후 바뀔 수 있으므로 실행 시 commit을 다시 확인한다.

| ref | 확인 commit | 의미 |
| --- | --- | --- |
| 로컬 `kdh` | `8445664af8de1697e1f42358bd8a391e15e26ec8` | 현재 로컬 설계·기존 자료. 최신 선수별 결과가 모두 있는 상태는 아님 |
| `cm` | `ff6a1f8310b33ccc44300b7186da65255e22f401` | 11/19 세 선수 RQ3 상세 비교와 Ohtani/Darvish 후속 실행 코드 |
| `yjh` | `8f19938f015880bb1065dd606d1efc5d50151ce4` | 11/8 전처리·feature pipeline·handoff. 11/19 Drive와 동일 version이라고 검증하지 않음 |
| `jihye` | `ae432b0063801c518e707688e501aa55eb9b28df` | 11/9 시점 자료. 최신 cross-player RQ1/RQ2 전체가 올라왔다고 확인하지 못함 |
| `main` | `fd28077e5f19fa798068abd8f737859eceaa65bb` | 최신 팀 작업을 대표한다고 가정하지 않음 |

### RQ3 재사용 후보

- [세 선수 상세 비교 보고서 — 고정 commit](https://github.com/jhkim23/timeseries-team1/blob/ff6a1f8310b33ccc44300b7186da65255e22f401/analysis/rq3_modeling/reports/three_pitcher_comparison/README.md)
- [Ohtani/Darvish 후속 보고서 — 고정 commit](https://github.com/jhkim23/timeseries-team1/blob/ff6a1f8310b33ccc44300b7186da65255e22f401/analysis/rq3_modeling/reports/multi_pitcher_followup/README.md)
- [후속 실행 코드 — 고정 commit](https://github.com/jhkim23/timeseries-team1/blob/ff6a1f8310b33ccc44300b7186da65255e22f401/analysis/rq3_modeling/scripts/run_multi_pitcher_followup.py)
- `analysis/rq3_modeling/src/`: `fixed_delivery.py`, `prefix_data.py`, `split.py`, `dtw_prefix.py`, `evaluation.py` 등. 함수별 실제 재사용 가능성은 구현 담당자가 확인한다.
- `reports/cole_followup/`, `cole_followup_pilot_superseded/`, `e7_recovery/`: 과거 test 노출·제외·회복 이력. 새 FMPT 평가 독립성 확인에 중요하다.

후속 보고서에는 공식 Statcast CSV와 StatsAPI로 pitch/game/date/type/pitcher identity를 crosscheck했다고 기록돼 있다. 따라서 Drive 전처리본의 빈 `game_pk`·count를 해결하는 구현 후보가 존재한다. 다만 source CSV와 enriched input, sources manifest는 당시 `/private/tmp`에 있었고 repo에 영구 저장된 입력이 아니므로 **코드만 있으면 바로 재실행된다고 보지 않는다**. 원본 재확보·환경·경로 설정과 join 검증이 필요하다. 이번에는 해당 보고서의 저장 결과와 파일 경로를 읽었으며 그 join을 다시 실행하지 않았다.

### 저장된 RQ3 표본

| 선수 | Train 투구/game | Validation 투구/game | Test 투구/game |
| --- | ---: | ---: | ---: |
| Cole | 1,662 / 85 | 423 / 25 | 382 / 21 |
| Ohtani | 973 / 66 | 85 / 7 | 167 / 12 |
| Darvish | 1,049 / 97 | 275 / 22 | 181 / 15 |

이 표는 **FML 후속 실험의 cohort**다. FMPT의 FF/SI별 유효 수량이나 새 split이 아니다. FML 보고서는 source FPS>45·5–32frame prefix·특정 exact-join/QC 조건을 사용했다. 전처리 문서의 30fps feature 대상·main FF 세트와 분모가 다르다. 지혜의 팀 메시지에 나온 Cole 1,498투구·84경기 역시 RQ1/RQ2 표본으로, 위 RQ3 1,662·85와 같다고 쓰지 않는다. UID manifest로 대조할 일이다.

저장 결과는 위치 예측이 약하고 pose 추가 이득이 일관되지 않다는 사용자의 설명에 부합한다. 그러나 full-clip event detection, no manual event adjudication, 과거 source coverage 열람 등 한계도 보고서에 있다. 따라서 null 결과를 측정·평가의 모든 문제가 해결된 증거로 확대하지 않는다.

### 전처리 재사용 후보

[yjh feature 구현 — 고정 commit](https://github.com/jhkim23/timeseries-team1/blob/8f19938f015880bb1065dd606d1efc5d50151ce4/preprocessing/s8_features.py)에서 projected angle, normalized distance, relative geometry, speed, event snapshot, phase summary, Osawa variant와 dictionary 생성 구현을 확인했다. 예전 로컬 handoff에 후보로만 적혀 있던 feature가 최신 코드에는 구현돼 있을 수 있다. 로컬 `preprocess/`의 구현 상태를 Drive의 `preprocessing/`에 그대로 적용하지 않는다.

## 3. 새 Drive 폴더의 구성

공유 root: [timeseries 공유 폴더](https://drive.google.com/drive/folders/1AtmWT1Zo5K2e-prub1EO589OFEngvcAr)

| 대상 | 경로와 링크 |
| --- | --- |
| Darvish 프로젝트 | [TimeSeriesProject_darvish](https://drive.google.com/drive/folders/1IvMxHLgDxIoJrqPHTizpGnBoLE3XF4n2) |
| Darvish docs | [docs](https://drive.google.com/drive/folders/1K7snTH-UNEK9MrpWADmq_odX7SyOknOE) |
| Darvish 코드 | [preprocessing](https://drive.google.com/drive/folders/1cNJ5VDGFwPTKRfEEb4qw7jXL75F1gVgh) |
| Darvish run | [data/runs/yu_darvish_v2](https://drive.google.com/drive/folders/10VhO1LOz78H-d7VWlm6wOCN8FdxLVj3Y) |
| Darvish labels | [data/labels](https://drive.google.com/drive/folders/1Cy7E3ZE7SJ1mKuGwPq3EHN25fNZ3WNnd) |
| Ohtani 프로젝트 | [TimeSeriesProject_ohtani](https://drive.google.com/drive/folders/1KNRZ82Tf9k0tTh3nH-EPp9lNzHlRr9gt) |
| Ohtani docs | [docs](https://drive.google.com/drive/folders/14IqKlfpDV6JE9CB1liLMWCLrKAnlZmyp) |
| Ohtani 코드 | [preprocessing](https://drive.google.com/drive/folders/1Qu877ZcZF3G97qCMnllpkTAYxMsifLBJ) |
| Ohtani run | [data/runs/shohei_ohtani_v2](https://drive.google.com/drive/folders/1v_JNueFi2TdsBrypFRZx-i9YhcU0wW1X) |
| Ohtani labels | [data/labels](https://drive.google.com/drive/folders/1FyMVYmLgvG4hIX_iIS8Omdi-vZ3E5xtc) |
| Cole 포함 기존 전처리 | [Preprocessing & Feature](https://drive.google.com/drive/folders/12c8PLwNkV1Cly68TiB9c0stq4DG9URFa) 아래 `TimeSeriesProject_v2` |

구조상 각 선수는 `raw`, `labels`, `runs`, `preprocessing`, `docs`로 나뉜다. Code에는 `prepare_inputs_v2.py`, `run_pipeline.py`, `s1_select.py`부터 `s8_features.py`, `rq3_inputs.py`, `verify_lineage.py`, `compare_alignment.py`, `feature_validation.py`와 선수별 YAML이 있다. YAML은 metadata 존재를 확인했지만 connector readable text가 비어 내용을 읽지 못했다. 설정 값을 추측해 복사하지 말고 구현 시 raw 파일을 확인한다.

기존 [TimeSeriesProject archive 폴더](https://drive.google.com/drive/folders/12LeH9qfM21nnFtDbF4RSBtgTgY-90zRf)의 ZIP은 수 GB 단위이며 connector 대용량 제한으로 내부를 읽지 못했다. **새 폴더에서는 개별 문서·파일을 확인할 수 있었으므로 이 제한을 전체 데이터 접근 불가로 일반화하지 않는다.**

## 4. 직접 읽은 전처리 근거

- [Darvish 결과 문서](https://drive.google.com/file/d/1mxPQ8L5SGZ-z1Y8GaqYiFaaSXzmSkiom/view)
- [Ohtani 결과 문서](https://drive.google.com/file/d/1gF2LstQNU-jm-964eckgvxEQ8lxD7ePJ/view)
- [공통 known-issues AI handoff](https://drive.google.com/file/d/11E7ddNuIrYW1HBLsLkLWjZs3fO1bvLw4/view)
- [Darvish label audit](https://drive.google.com/file/d/1uoCruaiGYhJS2ZzBSDOEhcXdZE7czFa-/view)
- [Ohtani label audit](https://drive.google.com/file/d/1JalHRe2H-NRVJSvzeAOnB1nss_nG4Skd/view)
- [Darvish feature log](https://drive.google.com/file/d/13yHCpoQiScerp9A-S50E98oF1nA3ycMO/view), [Ohtani feature log](https://drive.google.com/file/d/1M39s6ahkrQSmquSi4EtFVjda8QbAA2-i/view)

| 보고 항목 | Darvish | Ohtani |
| --- | ---: | ---: |
| 원본 clip | 3,599 | 1,558 |
| FF / SI | 2,443 / 1,156 | 1,418 / 140 |
| 단계1 유지 | 3,326 | 1,442 |
| 단계4 event 성공 | 3,242 | 1,418 |
| 정규화·feature 대상 | 2,982 | 1,248 |
| main_FF_2022_23 | 463 / 52game | 594 / 51game |
| extension_60fps | 1,363 / 130game | 647 / 58game |
| compare_2016_17_30fps | 1,156 / 48game | 해당 세트 미보고 |
| 시계열 feature / 요약 열 | 96 / 295 | 96 / 295 |
| dictionary registry 행 | 391 | 391 |
| cutoff FS 입력 로그의 투구 수 | 2,238 | 1,114 |

마지막 수량도 `all_data` RQ3 입력 로그의 수량이며 FMPT train/test bank 수량이 아니다. 전체 run의 295개 요약 열과 main FF 세트에서 검증한261개 feature는 분석 대상·열 범위가 다를 수 있다. 서로 같은 feature 개수라고 합치지 않는다.

### 실제 파일로 존재를 확인한 산출물

각 run root에 `pose.npz`, `pose_compact.npz`, `s1_selection.csv`, `s2_summary.csv`, `s3_summary.csv`, `s4_events.csv`, `s4_interval_ranges.csv`와 log가 있다. `features/`에는 다음이 있다.

- `features_ts.npz`, `features_ts_nosmooth.npz`
- `features_scalar.csv`, `feature_dictionary.csv`
- `features_aligned_dba.npz`, `features_release_window.npz`
- `rq3_inputs/all_data/cutoff_fs/`: `S.csv`, `T.csv`, `U.csv`, `Q.npz`, `P_prefix_dtw.csv`

예를 들어 Ohtani `features_ts.npz`는 metadata상 약95MB, Darvish는 약238MB다. 파일 존재·크기와 실제 loader 호환성·schema·정답 연결 검증은 별개다. Full release window와 `cutoff_br`도 존재하지만 이번 core 입력에서 제외한다. **파일에 있는 S/T/U 명칭을 새 M1–M5와 동일시하지 않는다.**

### 주요 문제와 계획에 반영한 처리

| 원본 문서의 문제 | 이번 연구의 조치 |
| --- | --- |
| `game_pk` 전체 결측, 날짜 proxy 사용 | Git RQ3 exact join을 재검증해 실제 game ID 확보; proxy 상태 보존 |
| Ohtani FS 조기 검출 약40%, Darvish 약20% | Development manual event 검수·새 rule 검토, label-blind QC 고정 |
| `d_fs_br_ms≤250` 임시 제한 제안 | 진단 참고로만 사용; FS→BR 입력 복귀나 FS GT 검증으로 해석하지 않음 |
| Darvish Onset main62% 결측 | Onset feature를 PKH→FS core에서 제외; detector 수정은 후속 |
| Count 결측, QC-pass flag 없음 | 공식 join과 QC 실측 확인; 없으면 unavailable, pass로 임의 변환하지 않음 |
| All-data DBA/reference·full-window feature 존재 | Train-only·prefix 재계산, main은 linear phase |
| feature tier가 FS 오류를 검출하지 못함 | tier와 별도로 event·availability·fit scope 검증 |

## 5. 기존 문서에서 이어받은 내용과 바꾼 내용

| 기존 자료 | 이어받은 내용 | FMPT에서 조정한 내용 |
| --- | --- | --- |
| `project_design.md`, `project_design_detailed.md` | 원본·시간축 보존, motion·timing 구분, static–temporal 비교 | 11/22에는 within-pitcher FF/SI를 제안했으며 11/24부터 FF/SL 우선으로 변경 |
| `AI_HANDOFF_project_design.md` | source·version·입력/출력·검증·다음 행동을 남기는 계약 | 장문의 과거 후보 전체 대신 이번 task T00–T09·C9를 명시 |
| `measurement_quality_and_evaluation_plan.md` | camera·occlusion·event·join·game split·train-only fit | zone label audit를 pitch-type identity와 exposure audit로 바꿈 |
| 기존 Notion FMPT 상세 설계 | 투수별 binary pilot, PKH→FS, M0–M5, 해석 경계 | 실제 Drive·Git 위치, 일정, 산출물, 새 core bank·운영 기준 추가 |
| 팀 대화 | RQ1/RQ2/RQ3의 cross-player 후속 결과, 기존 역할 | 결과 원본 미확인 부분을 표시하고 역할은 제안으로 유지 |

11/22에 확인한 FF–SI 우선안은 11/24 사용자 결정으로 FF–SL 우선안으로 대체됐다. SL 확보·필요분 선행 추출, 11/29 목표, 로컬 docs+Notion 요약을 현재 기준으로 적용한다. Primary 투수·구체 QC·model grid·support 기준은 데이터를 보고 잠글 실행 제안이다.

## 6. 아직 확인해야 할 일

- Cole·Ohtani·Darvish별 FF/SL metadata·영상·pose·전처리 확보 수량과 source identity.
- 각 선수 QC 후 FF/SL×game 수량·mixed game·camera/FPS/season overlap.
- SL 미확보분의 추출 범위와 원천 SL/ST label 구분. 기존 FF/SI 수량은 과거 기록으로 보존.
- 원본 label과 공식 pitch type의 exact match·충돌·중복 수량.
- 최신 RQ1/RQ2 cross-player 코드·입력 UID manifest와 과거9개 feature의 정확한 mapping.
- FS 오류의 이번 독립 검수와 수정 효과. 원 문서의 정상/비정상 분류를 새 GT로 사용하지 않음.
- 11/19 Drive 코드와 yjh branch, cm 후속 코드 사이의 실제 차이·환경·loader 계약.
- NPZ의 실제 key·shape·mask·시간축·UID 연결, predictor의 future dependence.
- 기존 FML test/설계 노출 경기 목록과 새 FMPT split의 관계.

이 항목들은 이번 연구를 시작하지 못한다는 뜻이 아니다. T01–T04가 넘겨야 할 구체적인 선행 산출물이며, 완료 전에는 모델 성능을 신뢰할 수 있는 최종 결과로 보고하지 않는다.

## 7. 외부 원천과 해석 범위

공식 field 정의는 [Baseball Savant CSV documentation](https://baseballsavant.mlb.com/csv-docs)을 따른다. `pitch_type`, `game_pk`, 투구·타석 번호, 투구 전 count 등을 목적에 맞게 검증한다. 구속·spin·zone·투구 결과는 audit의 보조 metadata일 수 있으나 pose 기반 구종 predictor로 쓰지 않는다.

[Picklebot-2M card](https://huggingface.co/datasets/hbfreed/Picklebot-2M)는 구종·날짜·영상 play link·count 등 metadata를 보여준다. 원래 dataset split은 우리의 game-disjoint split 검증을 대신하지 않는다. Metadata에 데이터가 있다는 사실과 해당 투구의 pose가 추출·QC 완료됐다는 사실을 구분한다.

이번 문서는 원본 source를 연결한 확인 기록이다. 향후 파일 변경 시 새 확인일·commit·SHA-256·run ID와 실제 검증 범위를 갱신하고, 과거 결과와 실패 이력을 삭제하지 않는다.
