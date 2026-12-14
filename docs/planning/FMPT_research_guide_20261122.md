# FMPT 연구 설명서와 11월 29일까지의 실행 계획

작성일: 2026-11-22 · 갱신일: 2026-11-24 · 작성: 김동후의 Codex · 상태: 실행을 위한 설계안. FMPT 실험을 수행한 결과 보고서가 아니다.

## 먼저 읽을 내용

이번 연구는 **같은 투수가 던진 서로 다른 구종을 PKH→FS의 2D pose로 구분할 수 있는지, 여러 자세·연속 궤적·실제 소요 시간이 각각 얼마나 도움이 되는지** 확인한다. 2026-11-24 사용자 결정에 따라 FF–SL을 우선 비교한다. 직구 계열과 변화구 계열의 차이가 더 큰 조합부터 살펴보려는 선택이며, 실제 동작 차이와 예측 이득은 검증 대상이다. SL 확보·전처리 상태를 먼저 확인하고 부족분을 추출한 뒤 FF–SL pilot을 진행한다. 1차 결과 목표는 **2026년 11월 29일 일요일**이다. 11/29 목표와 로컬 문서·Notion 요약 방식은 유지한다. 11/22의 기존 FF–SI 우선안은 이번 FF–SL 우선 결정으로 대체됐다.

전체 흐름과 담당 작업은 이 문서에서 읽고, 실제 작업을 맡은 agent는 [에이전트 실행 지침](FMPT_agent_execution_plan_20261122.md)을 함께 읽는다. 자료와 코드의 정확한 위치, 이번 확인의 한계는 [자료·코드 확인 기록](FMPT_data_and_code_audit_20261122.md)에 모았다. 제안된 담당 배분과 세부 threshold는 팀 전체의 확정된 약속이 아니며, 아래 결정 절차에 따라 고정한다.

기존 `project_design.md` 등은 FML 연구의 배경과 방법을 보존한다. **이번 FMPT의 target·관측 구간·일정은 이 문서를 우선 적용**한다. 원본 시간축, 투구 식별, game split, train-only fitting, 품질 검증 등 기존 연구 원칙은 이어받는다.

## 1. FML에서 무엇을 확인했고, 무엇을 바꾸나

중간 발표 이후 Cole뿐 아니라 Ohtani·Darvish에서도 위치 예측을 확인했다. 팀 대화에 따르면 RQ1에서 팔꿈치 궤적의 퍼짐이 FS 이후 증가하는 경향이 공통으로 관찰됐고, 무릎은 평활화에 따라 차이가 달랐다. RQ2에서는 같은 경기의 같은 zone·다른 zone 투구를 비교했지만 다중비교 보정 후 뚜렷한 연관성이 확인되지 않았다. RQ3의 세 선수 비교 결과도 pose를 넣었을 때 위치 예측이 일관되게 개선된다는 근거를 주지 못했다. Git의 저장된 RQ3 보고서는 이번에 직접 확인했다. RQ1·RQ2의 최신 cross-player 수치는 사용자가 전달한 팀 대화를 근거로 하며 원본 산출물 대조는 남아 있다.

Cole timing의 이전 결과와 새 결과는 표본이 다르다. 이전 960투구·43경기의 -5.52 ms, Holm p=.026과 새 학습 표본 1,498투구·84경기의 -4.60 ms, 보정 p=.156은 같은 방향이지만 유의성이 재현되지 않았다. 이를 동작 정보가 전혀 없다는 증명이나 세 선수 모두 완전히 동일한 결과라고 쓰지 않는다.

FMPT에서는 같은 motion을 **최종 위치 대신 구종**과 연결한다. 구종에 따라 준비 자세, 팔·다리의 상대 움직임, 전체 tempo가 다를 수 있는지가 질문이다. 구종이면 반드시 잘 맞는다고 가정하지 않는다. 우선 FF–SL처럼 직구와 변화구 계열을 비교해 동작 차이가 나타나는지 확인한다. 구종 특성의 차이가 PKH→FS의 pose 차이나 높은 분류 성능으로 반드시 이어진다고 가정하지 않는다. 기존 FF–SI 자료는 source audit와 구현 참고 자료로 보존한다.

**이미 완료한 FML 검정을 다시 돌리는 일은 이번 core 작업에 없다.** FML 결과와 실패·노출 이력은 보존하고 FMPT 설계에 필요한 부분만 재사용한다. FS→BR은 품질 문제에 따른 기존 제외를 유지한다.

## 2. 연구 질문을 어떻게 나누나

| 질문 | 쉽게 말하면 | 받을 결과 |
| --- | --- | --- |
| RQ1: within-type consistency / between-type difference | 같은 구종 안에서 동작이 얼마나 비슷하고, FF와 SL의 평균 궤적은 어느 구간에서 다른가? | 구종별 mean·SD 궤적, game별 차이, 유효 표본, PKH→FS duration 분포 |
| RQ2: 차이의 안정성과 motion cue | 관찰된 차이가 여러 경기에서 같은 방향인가? camera·결측·FS 오류 때문에 생긴 차이일 가능성은 없는가? | 소수의 사전 지정 feature·phase 효과크기, game bootstrap CI, 보정 p값, QC sensitivity |
| RQ3: 새 경기의 구종 예측 | 보지 않은 경기에서도 구종을 구분하는가? static보다 trajectory와 실제 timing을 더하면 좋아지는가? | 고정 test의 baseline·입력 ablation, 같은 투구에서의 성능 차이와 불확실성 |

세 질문은 서로 다른 증거를 준다. 평균 궤적이 달라도 새 경기 예측이 잘되지 않을 수 있다. 분류가 잘돼도 그 원인이 사람이 인지하는 pitch tipping이나 실제 3D biomechanics라고 단정할 수 없다.

## 3. 지금 있는 자료와 가장 먼저 해결할 문제

새 [공유 Drive 폴더](https://drive.google.com/drive/folders/1AtmWT1Zo5K2e-prub1EO589OFEngvcAr)에는 선수별 코드, pose, event, feature, dictionary, 인수인계 문서가 개별 파일로 있다. 11/22에 원본 전처리 문서와 로그를 읽었으며 수백 MB NPZ 전체를 내려받아 실험한 것은 아니다.

| 항목 | Darvish | Ohtani | 해석 |
| --- | ---: | ---: | --- |
| 원본 클립 | 3,599 | 1,558 | 고유 투구·유효 표본과 아직 구분해야 함 |
| 원본 FF / SI | 2,443 / 1,156 | 1,418 / 140 | 전처리 담당자의 label audit 기준, QC 이후 수량은 아님 |
| FF / SI가 있는 날짜 proxy 수 | 181 / 168 | 86 / 25 | 두 구종이 함께 있는 실제 game 수는 아직 미확인 |
| feature 생성 대상 | 2,982 | 1,248 | 구종별 유지 수량과 재생성 필요 범위를 확인해야 함 |
| 기존 `main_FF_2022_23` | 463투구·52경기 | 594투구·51경기 | **FF 전용**이므로 FMPT cohort로 그대로 쓰지 않음 |
| 보고된 FS 조기 검출 | main 약 20% | main 약 40% | 기존 문서의 진단이며 이번 독립 검수 결과는 아님 |

**위 표는 기존 FF–SI 자료의 확인 기록이며 SL 수량이 아니다.** 11/24부터 주 pair는 FF–SL이다. 현재 SL metadata·영상·pose·전처리 완료본과 QC 후 수량은 미확인이다. Cole·Ohtani·Darvish별 FF/SL 확보 현황과 같은 경기 내 두 구종의 support를 먼저 확인하고 필요한 SL을 추출한다. 주 투수는 이 결과와 FS 품질로 정하며, 기존 SI 수량에 근거한 Darvish 우선 판단은 더 이상 적용하지 않는다. SL과 ST는 원천 label과 season별 정의를 확인하며 임의 합치지 않는다.

가장 중요한 선행 작업은 다음과 같다.

1. **투구 식별:** `video_id → pitch_uid → game_pk → pitch_type`을 연결한다. 전처리 Drive 문서는 `game_pk`와 count가 없다고 기록했지만, 최신 Git RQ3 코드는 Statcast·StatsAPI로 보완한 이력이 있다. 그 join을 재사용하되 임시 입력·원본 CSV는 재확보하고 재검증한다. 날짜만 같은 기록을 임의로 같은 투구에 붙이지 않는다.
2. **FS 검수:** 전처리 담당자는 Ohtani·Darvish의 앞발이 공중에서 느려지는 순간을 FS로 오인하는 사례를 기록했다. FS가 틀리면 static pose, event delta, duration, 궤적 끝점이 동시에 틀린다. 모델을 복잡하게 만들기 전에 해결한다.
3. **입력 범위 정리:** 최신 로그에는 96개 시계열 feature와 295개 요약 열이 있다. BR*·전체 구간 요약·QC 열도 포함되므로 전부 모델에 넣지 않는다. 기존 RQ1의 9개 feature와도 같은 목록이라고 가정하지 않는다.
4. **분할 보호:** RQ2나 모델 결과를 보기 전에 game 단위 train/validation/test를 고정한다. 기존 FML test 노출 경기와 새 FMPT test는 구분한다.

FS 문제에 대한 임시 지표 `d_fs_br_ms > 250`은 진단에만 참고한다. FS→BR을 연구 입력으로 되살리지 않으며, 그 수치만으로 정상 FS가 검증됐다고 보지 않는다. Darvish의 Onset 결측 문제는 이번 PKH→FS core에 Onset feature를 넣지 않는 방식으로 범위를 줄인다. Onset detector 수정은 필수 과제가 아니다.

## 4. 실험은 무엇을 비교하나

한 투수의 FF=0, SL=1 binary classification을 먼저 수행한다. 각 투수는 별도로 분석하고, 세 투수를 합친 높은 점수를 주 결과로 만들지 않는다. 한 투수에서 시작한 뒤 같은 절차를 다른 투수에 적용하는 것과, 다른 투수에게 곧바로 일반화하는 것은 별개다.

Core geometry는 구현이 확인된 8개 projected joint angle과 throwing wrist–pelvis distance를 묶은 **새 C9 bank**로 제안한다. 이 C9는 과거 RQ1의 9개 feature를 재현했다는 뜻이 아니다. 정확한 이름·정의와 마스크는 실행 지침에 있다. 모든 비교에서 같은 bank를 사용한다. Raw coordinate와 더 넓은 feature bank는 core 결과 이후 보조 분석으로 둔다.

Static 비교의 의미를 지키기 위해 core의 event 값은 **평활화하지 않은 해당 frame의 관측 geometry**로 만든다. 여러 frame으로 평활화한 FS 값을 single-pose 정보라고 부르면 앞선 움직임이 이미 들어간다. 평활화 버전은 계산 범위를 명시한 sensitivity로 따로 비교한다.

| 조건 | 보는 정보 | 비교하려는 내용 |
| --- | --- | --- |
| M0a | 학습 자료의 구종 빈도 | 아무 동작도 보지 않는 기준 |
| M0b | count·타자 stance 등 실제 확보한 pre-pitch context | 동작 없이 경기 상황만으로 얻는 기준 |
| M1 | FS의 C9 한 자세 | static 기준 |
| M2 | PKH와 FS의 C9 | 두 event를 함께 보는 효과 |
| M3 | M2 + PKH→FS 변화량 | 같은 관측값을 변화량으로 표현하는 효과 |
| M4 | M3 + PKH→FS C9 궤적 | 두 자세 사이의 동작을 더 보는 효과 |
| M5 | M4 + 실제 PKH→FS duration | 동작의 모양에 실제 소요 시간을 더하는 효과 |
| U | M3 + 같은 frame들의 mean·SD·min·max | 연속 궤적과 순서 없는 요약의 차이를 보는 보조 조건 |

예를 들어 PKH 팔꿈치 80°, FS 팔꿈치 100°를 이미 봤다면 delta 20°는 새로운 관측 정보가 아니다. M2→M3의 개선은 모델이 차이를 이용하기 쉬워졌다는 뜻이다. M3→M4의 개선은 중간 자세를 더 보는 가치이며, 순서 자체의 가치라고 하려면 추가 order control이 필요하다. M4→M5는 실제 duration의 추가 가치를 평가한다.

Core는 regularized Logistic Regression과 작은 tree ensemble을 같은 입력 단계에 적용한다. 큰 sequence model을 작은 static 모델과만 비교해 temporal 효과를 주장하지 않는다. TCN·GRU 구현은 Git에서 찾았으므로 후속 재사용은 가능하지만, core의 선행 조건은 아니다. 시간 여유가 있을 때 같은 frame·동일 architecture의 ordered/permuted 비교를 수행한다.

공통 궤적 축은 PKH=0, FS=1의 32개 상대 phase로 만든다. 이것은 실제 초 단위 시간이 아니다. Core는 linear phase resampling으로 시작하고, DTW는 train-only 공통 template을 만들 수 있을 때 sensitivity로 둔다. 기존 `all_data` template이나 전체 구간 path의 앞부분을 재사용하지 않는다.

## 5. 결과를 믿기 위한 공통 규칙

- 같은 `game_pk`의 투구와 같은 투구의 복수 영상은 서로 다른 split으로 나누지 않는다. 대표 영상은 label·성능을 보지 않는 사전 QC 규칙으로 고른다.
- Label 관계를 탐색하는 RQ1·RQ2는 우선 train만 사용한다. Imputation, scaling, reference, feature selection은 train에 fit하고 validation에 적용한다. 최종 설정을 고정한 뒤 필요하면 train+validation에 재적합하고 test는 한 번 평가한다.
- 주 성능 지표는 binary **Balanced Accuracy**, 보조는 Macro-F1, FF·SL recall, confusion matrix, log loss다. 전체 Accuracy만으로 판단하지 않는다.
- 모델 간 차이는 같은 test 투구·같은 game 재표집의 paired bootstrap으로 평가한다. Seed 반복은 game 수 부족을 대신하지 못한다.
- FS와 smoothing·정규화의 미래 frame 의존성을 확인한다. 전체 영상으로 경계를 찾는 이번 설정은 **retrospective PKH→FS 분석**이다. 실시간 예측이나 타자의 실제 인지 시점을 입증했다고 쓰지 않는다.
- Context-only, pose-only, context+pose 비교를 구분한다. Pitch type·구속·spin·zone·투구 결과·미래 count는 predictor에서 제외한다. 날짜·game ID·video ID도 predictor로 쓰지 않는다.
- Broad feature 전체의 기존 `must_keep/core` 등급은 입력 허가가 아니다. 특히 FS 품질·시간 경계·fit scope를 별도로 통과해야 한다.

품질·표본이 부족하면 일정을 맞추기 위해 test를 반복 열거나 검증 조건을 낮추지 않는다. 11월 29일에는 조건을 만족한 pilot, 실패 원인, 추가 추출 명세까지 정리해도 유효한 1차 결과다.

## 6. 담당별로 무엇을 넘기나

기존 팀 대화의 역할을 바탕으로 한 배분안이다. 실제 수락·착수 여부를 추정하지 않는다. 팀원은 자신의 agent에게 아래 task ID를 지정하면 된다.

| 담당 제안 | 맡을 일 | 다음 담당자에게 넘길 것 |
| --- | --- | --- |
| 준호 + 담당 agent | T01 identity·cohort audit, T02 FS·pose QC, T04 feature 재구성 | 원본 연결표, 구종별 QC 전후 수량, event 검수, 32×9 bank·mask·duration·registry |
| 창민 + 담당 agent | T03 split·노출 이력, T06 baseline·ablation, T07 최종 평가 | 고정 split, 입력 차원·fit 기록, validation 선택, test predictions·paired CI |
| 지혜 + 담당 agent | T05 RQ1·RQ2, T08 그림·해석 지원 | train-only 구종 궤적·game 효과·보정 검정·QC sensitivity, 발표 가능한 그림과 설명 |
| 동후 + 담당 agent | T00 protocol 통합, T08 보고서·발표 근거, T09 추가 추출 결정 | 결정 기록, 변경 이유, 결과 해석, 다음 작업 우선순위 |

T01 이후 T03을 먼저 고정하고, T02·T04와 T06의 코드 준비를 나눠 진행한다. T05가 끝나야만 modeling code를 만들 수 있는 것은 아니다. 다만 RQ2 결과로 feature를 바꾸려면 train 범위와 변경 기록을 유지해야 한다.

## 7. 11월 29일까지의 일정안

세부 날짜는 작업 배분을 위한 제안이며 11월 29일 목표만 사용자 확인 사항이다.

| 날짜 | 작업 | 그날 끝에 확인할 산출물 |
| --- | --- | --- |
| 11/22 일 | 자료 위치·기존 결과 정리, protocol 초안, 담당 확인 | 이번 문서 3종, 공유 요약. 구현·실험 완료와 구분 |
| 11/23 월 | T01 identity·구종별 support, T03 split·노출 이력 | cohort audit, split lock, 잠정 주 대상 |
| 11/24 화 | T01 FF/SL 확보 현황, T09 필요한 SL 선행 추출, T02 FS 검수·T04 계약 준비 | SL 확보·추출 범위, 공통 입력 계약과 QC 기준 |
| 11/25 수 | T04 bank 생성·검증, T05 RQ1, T06 baseline | 같은 투구·feature로 baseline 실행 가능 |
| 11/26 목 | T05 RQ2, T06 M1–M5·U validation | 효과·불확실성, 입력 ablation, 설정 선택 근거 |
| 11/27 금 | QC sensitivity, 학습 범위·입력 시점 점검 | protocol·모델 잠금, test 전 검토 체크리스트 |
| 11/28 토 | 준비된 cohort의 T07 test 1회 평가 | 성능·paired CI·실패 사례와 재현 manifest |
| 11/29 일 | T08 보고서·발표 근거, T09 다음 실험 정리 | 1차 결과 문서, 핵심 그림·표·claim, 후속 작업 |

11/24까지 FS를 신뢰할 수 없다면, event가 검수된 개발 표본의 기술 분석과 baseline만 진행하고 자동 FS 기반 결과는 exploratory로 표시한다. 11/27까지 새 test support가 부족하면 test 평가를 강행하지 않고 grouped development validation과 추가 추출 명세를 보고한다. 11월 29일 목표는 유지하되 SL 준비가 늦어지면 확보 현황·추출 계획·검증 가능한 개발 결과를 1차 결과로 낸다. FF–SL 자료가 준비되기 전에 해당 pair의 분석 완료를 보고하지 않는다.

## 8. SL 선행 확보와 후속 추가 추출

SL 확보 여부가 미확인이므로 T01과 T09에서 필요한 SL 추출을 선행한다. 기존 FF–SI pilot 완료를 FF–SL 착수의 조건으로 두지 않는다. **분류가 낮다는 이유만으로 바로 구종을 바꾸지 않는다.** 먼저 identity·FS·두 구종의 같은 경기 support·camera/FPS/season 혼입을 확인한다.

| pilot에서 확인한 상황 | 다음 행동 |
| --- | --- |
| 특정 구종의 유효 투구·game 수 부족 | 같은 투수·기존 구종의 부족 game/season을 우선 보완 |
| FF와 SL이 서로 다른 season/view에서만 관측 | 두 구종을 같은 game/view에서 얻는 자료를 우선 추출 |
| FS/pose 품질 자체가 부족 | detector·추출 품질을 먼저 수정; 같은 오류 데이터를 대량 추가하지 않음 |
| 품질·support는 충분하지만 FF–SL 차이가 작음 | 현재 null 결과를 보존하고, FF–CH/FF–CU 등 후속 pair는 별도 protocol로 제안 |
| 한 투수에서 안정된 결과 | 같은 pair를 다른 투수에서 재현; unseen-pitcher 검증은 별도 확장 |

FF–SL이 현재 주 pair이고, FF–CH·FF–CU 등은 후속 후보로 남긴다. SL을 포함한 추가 구종의 확보 수량은 아직 확인되지 않았다. Picklebot metadata에서 구종·선수·season·game별 가능 수량을 먼저 세고, 중복 play ID를 제거한 뒤 목적에 맞는 추출 목록을 만든다. 기존 test 결과를 본 뒤 새 구종을 택했다면 별도 탐색 실험으로 기록한다.

Picklebot-2M은 balls와 called strikes를 모은 자료이므로 실제 경기의 모든 투구를 대표하지 않는다. 같은 제한이 기존 추출본에도 보이며 결과의 적용 범위에 적어야 한다. 원래 dataset split을 그대로 쓰지 않고 우리가 검증한 game 단위 split을 사용한다. [Picklebot-2M dataset card](https://huggingface.co/datasets/hbfreed/Picklebot-2M)

## 9. 발표·보고서에 남길 결과

1. **전환 근거:** FML RQ1–RQ3에서 확인한 결과와 남은 한계를 한 표로 정리한다. 통계적 비유의성을 정보 부재로 바꾸지 않는다.
2. **자료 흐름:** 원본→identity→QC→FS→최종 cohort의 구종별 수량과 제외 이유를 표시한다.
3. **동작 비교:** 투수별 FF·SL 궤적, game별 차이와 duration을 같은 축·같은 단위로 그린다. 구종 색은 전 문서에서 FF=파랑, SL=주황으로 통일한다.
4. **입력 ablation:** M0a/M0b/M1–M5/U의 BA와 paired gain을 보여준다. 기준 모델과의 단순 점수 차이만으로 유의성을 선언하지 않는다.
5. **품질·해석:** FS 검수, 더 엄격한 QC, FPS·view·season별 결과를 붙인다. 조건이 다른 투수의 점수를 능력 순위로 정렬하지 않는다.
6. **Claim 기록:** 주장 문장, 근거 파일·행·figure, 표본·split·run ID, 허용 해석과 금지 해석을 한 줄씩 연결한다. 결과가 없으면 수치를 채우지 않는다.

M4가 M3보다 일관되게 좋으면 “두 event 사이 궤적을 추가했을 때 새 경기의 구종 예측이 개선됐다”고 쓸 수 있다. M5만 좋아지면 실제 duration의 가치를 중심으로 설명한다. RQ2 차이는 있지만 RQ3가 실패하면 game·camera 혼입이나 표본 부족을 점검하고 관련성과 일반화의 차이를 설명한다. 모든 조건이 baseline과 비슷하면 현재 PKH→FS 2D pose·FF–SL 조건에서 신뢰할 단서를 확인하지 못했다고 정리한다.

## 10. 선행연구와 이번 설계의 관계

Bright et al.의 broadcast 3D 연구는 event pose·geometry·delta로 구종을 다룬다. 우리는 그 결과를 재현하거나 같은 점수를 목표로 삼는 대신, 기존 2D 자료의 PKH→FS 범위에서 key pose·중간 궤적·duration의 추가 가치를 나눠 확인한다. 2D/3D, 관측 event, split이 달라 raw accuracy를 직접 비교하지 않는다. 해당 연구의 유사 fastball 구분 한계를 FF–SL에 그대로 적용하지 않는다. 이번 pair와 관측 구간의 분리 가능성은 별도로 평가한다. [Bright et al., 2026](https://arxiv.org/html/2603.04874v1)

Takamido et al.은 motion capture joint-angle time series와 Logistic Regression으로 구종 cue를 분석했다. 여기서 개인별·시간 구간별 비교라는 발상은 참고하지만, 통제된 3D 측정의 결과가 방송 2D와 FF–SL에 그대로 적용된다고 가정하지 않는다. [Takamido et al., 2026](https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0336554)

이 프로젝트에서 기여로 제안할 수 있는 것은 **제한된 관측 조건에서 어떤 표현이 실제로 추가 예측 가치를 보이는지, 그 결과가 game·측정 품질에 얼마나 의존하는지**를 분리한 분석이다. 연구의 최초성은 이번 확인만으로 선언하지 않는다.
