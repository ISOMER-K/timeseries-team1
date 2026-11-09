# RQ3 — Gerrit Cole 투구 동작의 13-Zone 예측과 시간 정보의 가치

> **저장 위치:** `analysis/rq3_modeling/README.md`<br>
> **개발 브랜치:** `cm`<br>
> **상태:** E0 소스 감사 완료, 고정 Validation/Test manifest 누락으로 `BLOCKED_MISSING_DATA`; 모델 학습·평가 결과 없음
> **진행 원칙:** 로컬 Jupyter Notebook 중심 → 소형 기준 모델 → 표현 통제 실험 → 모델 계열 확장 → 독립 경기 최종 평가 → 로컬 Git commit **(push 금지)**

## 0. 핵심 요약

RQ1에서 관찰된 2D 투구 동작의 변동이 반드시 구역(zone) 정보라는 뜻은 아니다. RQ2는 Gerrit Cole의 2022–2023 포심 학습 경기에서 PKH→FS 구간의 일부 **관절 각도·거리 특징과 zone 사이에 뚜렷한 통계적 연관성을 확인하지 못했다.** 다만 동일 zone 투구 쌍의 실제 PKH→FS 소요 시간 차이가 다른 zone 쌍보다 평균 **5.52ms 작았다**(탐색적 발견). 이 값만으로 **DTW가 열등하다거나 실제 시간축 표현이 예측에 유리하다는 사실은 입증되지 않았다.**

**RQ3의 중심 질문:** `투구 전 경기 맥락(Context)만 사용할 때에 비해 2D 포즈의 자세·움직임·실제 소요 시간을 추가하면, 한 번도 보지 못한 경기의 13-zone 예측이 개선되는가?` 그다음 `정렬된 geometry에 timing을 추가하는 것`, `정렬되지 않은 실제 시간축을 유지하는 것`, `각도·거리 대신 keypoint를 직접 사용하는 것`의 기여를 구별한다.

**실험 결과가 개선되지 않아도 유효한 연구 결과다.** 개선이 없으면 관찰 범위·표본·카메라·이벤트 정의·2D 관측 한계를 설명한다. 여러 투수·3D 복원은 후속 연구이지, 현재 Cole 테스트 성능을 보고 무제한 시도하는 절차가 아니다.

## 1. 선행 연구와 근거 문서 (먼저 읽기)

1. `docs/project_design.md`, `docs/project_design_detailed.md`, `docs/team_execution_checklist.md` — 원래의 0. 원본·DTW 대응 보존 → 1. Feature Engineering → 2. RQ1 → 3. RQ2 → 4. RQ3 설계 및 역할.
2. `analysis/GerritCole_RQ2_location_followup_20261109/HANDOFF.md`, `HANDOFF_AI.md`, `README.md` — RQ2 결과·QC·cutoff·데이터 경로·누수 계약.
3. `analysis/GerritCole_RQ1_results_20261109/` — RQ1 평균 궤적, 변동, 정렬·평활화 민감도, 실제 소요 시간.
4. `data/splits/Gerrit_Cole_FF_split_v1/`의 고정 split 및 승인 기록. 현재 ZIP에는 Train manifest만 있을 수 있으므로 validation/test 파일 **존재 여부부터 확인한다**.
5. 준호님 최신 비보정 전달본 `data/preprocessed/GerritCole_v2_no_affine/` (또는 사용자가 확인한 **실제** 경로). 저장 경로를 추측하여 다른 버전으로 대체하지 않는다.

새 데이터를 받거나 다른 프로젝트 버전을 발견하면 파일의 SHA-256, feature registry 버전, split 버전을 기록하고 먼저 협의·기록한다. 기존 RQ1/RQ2 분석, 전처리, 팀 문서를 함부로 변경하지 않는다.

## 2. 확정된 연구 경계

| 항목 | 계약 |
|---|---|
| 대상 | Gerrit Cole, 2022–2023, FF(포심), 66경기·1,622개 feature-cohort 투구 |
| Train | 43경기 / 1,040투구 — RQ2 후보 탐색과 RQ3 학습에 사용 |
| Validation | 10경기 / 249투구 — 모델·하이퍼파라미터·입력 표현 선택에만 사용 |
| Test | 13경기 / 333투구 — **최종 실험 계획·모델 선택을 봉인한 뒤 한 번만** 독립 평가 |
| 분할 단위 | `game_pk` (동일 경기 또는 동일 pitch가 split 사이에서 중복되면 즉시 오류) |
| 주 정답 | Savant raw zone 1–9, 11–14의 13-class (`zone_id` 0–12로 고정 인코딩) |
| 보조 정답 | **기록된 도착 위치**의 inside(1–9) / outside(11–14). 실제 심판의 ball/strike 판정과 혼동하지 않음 |
| 공통 cutoff | 검출된 **FS(Foot Strike)까지** — PKH(Peak Knee Height)→FS 관측 구간 |
| 분석 성격 | FS 검출기가 전체 클립의 BR* 정보를 참조하므로 **회고적 FS-cutoff 예측**, 실제 온라인/실시간 예측 주장 불가 |
| 제외 | FS 이후 프레임·특징, FS→BR* duration, 경기 ID/투구 ID, 실제 도착 zone·투구 결과에서 유래한 변수 |
| 카메라·보정 | 비보정(non-affine) 기준 전달본; camera view unknown을 임의로 보정 완료로 간주하지 않음 |

**표본 구분:** RQ1/RQ2의 공통 품질 표본 960투구는 정렬/통계 비교용 집합이다. RQ3 전체 Train 1,040투구를 자동으로 960개로 축소하지 않는다. 실험별 유효 표본 수와 제외 이유를 기록하고, 표현 간 공정 비교는 **같은 평가 투구의 교집합**에서 수행한다. 결측·QC 조건을 zone을 보고 수정하지 않는다.

**유의:** DTW 정렬은 동작을 시간축상 대응시키므로, 정렬 궤적만 놓고 실제 duration이 보존된다고 가정하면 안 된다. 원래 `timestamps_sec`나 `frame_indices`로 복원 가능한 duration/time map은 별도 취급한다.

## 3. 결과로 주장할 수 있는 것과 없는 것

- RQ2 관찰: 현재 검사한 geometry feature의 **일부 통계적 비교**에서는 zone·안/밖·방향별 유의한 차이가 뚜렷하지 않았다. 이것은 모든 motion–location 관계가 없다는 증명이 아니다.
- PKH→FS timing의 같은-zone 유사성은 **작은 탐색적 신호**다. 투구 쌍의 비독립성, game별 구조, event/QC 민감도를 반영해 해석한다. 5.52ms를 그대로 예측 성능으로 바꾸어 주장하지 않는다.
- RQ3에서 D+가 D보다 우수하면 **실제 timing의 추가 예측 가치**를 지지할 수 있다. R이 D보다 우수해도 정렬 방식·보간·모델 용량 차이가 있으므로 원인 단정은 금지한다.
- DL이 필수는 아니다. tabular baseline, 트리·커널, DTW-kNN, MiniRocket가 필수적인 비교 근거다. CNN/TCN/GRU/LSTM 및 확장 NN만 PyTorch 등이 필요하다.

## 4. 데이터 계약, 입력 검증, 누수 방지

### 4.1 우선 찾을 파일 — 실제 파일과 스키마를 읽고 기록

| 성격 | 후보 위치/키 | 사용 목적 |
|---|---|---|
| split | `data/splits/Gerrit_Cole_FF_split_v1/{train,validation,test}_manifest_v1.csv` 또는 검증된 `candidate_v1` manifest | pitch_uid/game_pk/zone/split |
| pose | `<delivery>/data/runs/gerrit_cole_v2/pose.npz`의 `A`, `valid`, `interpolated`, `frame_keep`, `kp_conf`, `timestamps_sec`, `frame_indices`, `video_id`, `length` | 원래 시간축 좌표·유효 마스크 |
| 원래 framewise geometry | `<run>/features/features_ts_nosmooth.npz`의 `X`, `feature_names`, `video_id`, `length` | S/U/T/R/D, prefix-only 변환 |
| scalar | `<run>/features/features_scalar.csv` (실제 경로 확인) | 비교용 후보·QC; **full-motion 요약을 cutoff 입력으로 재사용 금지** |
| events | `<run>/events/s4_events.csv` 등 실제 이벤트 파일 확인 | PKH/FS 시간 및 source-frame mapping |
| registry | `<run>/features/feature_dictionary.csv` | 각 특징의 계산 시점, 관절/좌표/단위, future dependency |
| labels/context | `<delivery>/data/labels/labels_context.csv` | 정답과 **투구 이전** 경기 상황만 |
| RQ2 evidence | `analysis/GerritCole_RQ2_location_followup_20261109/` | feature·구간 후보, QC, 탐색 근거 (예측 X의 직접 입력이 아님) |

위 경로는 인수인계의 **후보 경로**다. 로컬 전달본이 없거나 구조가 다르면 `MISSING_DATA`로 멈추고 경로·필요 항목을 보고한다. 이전 5,036개 코호트/`GerritCole_30fps_v1`을 최신 1,622개 자료인 것처럼 사용하지 않는다. 읽은 NPZ shape, 키, pitch↔frame offset, 고유 ID, null 비율, 해시를 `data_audit.json`에 보관한다.

### 4.2 누수 방지 12개 불변 조건

1. `pitch_uid`, `video_id`, `game_pk`, `zone_source_raw`, `zone_id`는 모델 X에서 **완전 제외**한다.
2. Pitch 결과 및 사후 정보(plate 결과, 실제 구속·궤적·공 위치·콜 판정, 이벤트 이후 정보)는 입력에 넣지 않는다. Context는 명시적 pre-pitch allowlist만 사용한다.
3. PKH와 검출 FS를 원본 frame/time으로 매핑한 뒤 **각 투구를 FS까지 먼저 자른다.** 이 뒤에 feature·DTW·요약값을 만든다.
4. 전체 투구에 맞춰 만든 DTW path의 앞부분을 잘라서 사용하지 않는다. **prefix-only DTW**를 학습 split의 template로 재적합한다.
5. Train/Validation/Test 또는 내부 fold를 넘나들며 scaling, imputation, PCA, template, feature selection, learned QC threshold를 fit하지 않는다.
6. 평활화(특히 중심 이동평균)·중앙차분 속도 등 FS 이후 프레임에 의존할 수 있는 변환을 차단한다. 원래 비평활화 흐름 또는 prefix-only causal 변환을 사용한다.
7. `BR*`와 FS 검출이 전체 영상을 참고했다는 사실을 명시한다. **회고적 실험이라는 한계는 코드를 고쳐도 자동으로 사라지지 않는다.**
8. 실제 시간 기반 실험에서 `timestamps_sec`·`delta_t`·elapsed seconds를 보존하고 `valid`·`interpolated`·`padding` mask를 구분한다. 길이 고정 리샘플링만 하고 실제 시간을 버리면 Real-time 실험이라고 부르지 않는다.
9. 같은 평가 투구·같은 관측구간·동일 분할에서 입력끼리 비교하며, 각 모델의 `n_train/n_val/n_test`, excluded IDs/reasons를 기록한다.
10. 완전히 다른 네트워크·차원 수를 비교하는 E4/E5 결과를 순수한 시간 효과로 오인하지 않는다. 같은 family, 비슷한 용량·예산의 비교를 별도로 둔다.
11. RQ2 Train 43경기에서 label을 보고 정한 feature는 그 전체 43경기의 label 기반 **탐색 결과**다. 같은 43경기 내부 CV를 독립 검증으로 주장하려면 RQ2 선택도 fold마다 재실행해야 한다. 기본 보고는 고정 Train/Val/Test 경계로 제한한다.
12. 모델 선택·피처·하이퍼파라미터·제외 기준을 확정하기 전까지 **Test 예측/점수/혼동행렬을 생성하지 않는다.** 결과를 본 뒤 재선택하면 확인적 독립 평가가 아니다.

### 4.3 FS·후기 구간 품질 근거

RQ2 인수인계에서 FS→BR*는 중앙값 약 133ms(29.97fps 기준 양 끝 약 5프레임), BR* 주변 손목 QC 충족 약 110/960. 후기 구간은 본 RQ3의 입력에서 **명시적으로 제외**한다. FS 전후 급변과 경계 ±1 프레임 민감도는 제한 사항으로 기술하고, `sample_audit.csv` 등으로 유효 샘플을 검증한다. **이유 없이 FS→BR*를 실험 중간에 추가하지 않는다.**

## 5. 입력 표현 사전 — 8개

| ID | 이름 | 정의 | 무엇을 검증? |
|---|---|---|---|
| **C** | Context-only | 투구 전 볼카운트·타석 방향 등 허용된 맥락 | 포즈 없이 어느 정도 예측? |
| **S** | Static | PKH→FS 구간의 사전에 고정된 한 프레임 (예: 검출 FS 시점)의 관절 자세 | 한 장면만으로 가능한가? |
| **U** | Unordered | 같은 구간 framewise geometry의 평균·SD·범위·분위수 등 **순서에 의존하지 않는** 요약 | 여러 프레임 관측 자체의 이점? |
| **T** | Temporal summary | U+각도 순변화/속도 요약/실제 PKH→FS duration 등; **geometry 변화만**과 **timing 추가** 별도 ablation | 움직임과 실제 시간의 추가 가치? |
| **D** | DTW-aligned geometry | **FS까지 제한하고 Train에서 재구성한** 참조로 정렬된 각도·거리 시퀀스 | 동작 형태의 예측력? |
| **D+** | D + real timing | D와 동일한 geometry에 원래 duration/warp timing 추가 | 정렬 표현에 시간 추가 효과? |
| **R** | Real-time geometry | 원래 timestamp/delta_t와 함께 각도·거리 순서를 보존한 가변 길이 시퀀스 | 실제 시간축 표현의 이점? |
| **K** | Real-time keypoints | 동일 시간축과 길이의 정규화 2D keypoint 시퀀스 + mask/timestamp | 손수 고른 geometry보다 원좌표가 좋은가? |

**표현 구분:** S/U/T/Q는 시간 정보 수준(단일 프레임/순서 없음/시간 요약/순서 있는 시퀀스), C/D/D+/R/K는 구체적 입력 표현이다. D/D+/R/K는 모두 **Q에 해당할 수 있다.** R/K가 RQ2의 핵심 가설보다 무조건 우월한 표현이라는 뜻이 아니다.

**기본 ablation:** `C`, `C+S`, `C+U`, `C+U+T_geometry`, `C+U+duration`, `C+T_full` / `D`, `D+duration`, `R`, `K` / 각 Q에 `C`를 동일 방식으로 융합하는 버전. Pose-only 대조군도 구성한다. `U+T_geometry`와 `U+duration`을 분리하여 시간 효과와 형태 변화 효과를 구분한다.

## 6. 연구 실험 E0–E7: 순서와 성공 조건

| 단계 | 실험·대표 입력 | 비교할 모델 | 결과물·목적 | 다음 단계 진입 조건 |
|---|---|---|---|---|
| **E0** | Data/split/leakage audit | 모델 없음 | IDs, schema, QC, mask, FS, feature lineage, overlap 검증 | 필수 테스트 100% 통과 |
| **E1** | Prior / C / duration-only | B0–B3 | 13-zone·안/밖 최소 기준, context 대비 timing 단독 가치 | 13-class label·확률 검증 |
| **E2** | S/U/T + C 및 pose-only | Logistic, LightGBM, RF + 전통 모델 확장 | 단일·다중·시간 요약 정보의 변화 비교 | 동일 표본 평가, 누수 0 |
| **E3** | D vs D+ | DTW-kNN, MiniRocket, TCN, GRU 등 | 실제 시간 추가 효과 | 합법 prefix DTW, 시간 복원 |
| **E4** | D vs R | 1D CNN, TCN, GRU/LSTM | 정렬과 실제 시간축 표현 비교 | 같은 channels/평가 표본/모델 budget |
| **E5** | R vs K | TCN, GRU/LSTM, 선택적 ST-GCN | geometry 요약과 정규화 좌표 비교 | 좌표·신뢰도·mask 관계 검증 |
| **E6** | 고정 입력에서 모델 계열 비교 | 모든 모델 후보 | 성능 개선이 특정 모델에만 의존하는가 | 모델당 결과/실패 사유 1행 이상 |
| **E7** | Frozen selection → Test once | 선정된 소수 대표 모델 + baselines | 고정 Test 13경기 독립 평가, 불확실성 | 선택/설정/해시 봉인 후 1회 실행 |

실험의 시간축 비교는 **동일 데이터를 사용하는 짝지은 비교**를 원칙으로 한다. 똑같은 검증 투구가 없으면 표현 효과를 단정하지 않는다. Test는 E7에서만 열린다.

### 6.1 전통적 기준 및 모델 후보 (총 29개 registry entry)

**기준 B0–B3 (4개)**

| ID | 모델 | 필수 이유 |
|---|---|---|
| B0 | Majority Class | 가장 빈도가 큰 zone 고정 예측 기준(Accuracy 함정 확인) |
| B1 | Frequency Prior | Train class 확률 예측 기준; log loss 비교 가능 |
| B2 | Context-only multinomial Logistic Regression | 투구 전 맥락만으로 가능한 예측력 |
| B3 | Timing-only Logistic Regression | RQ2 템포 단독 후보(실제 PKH→FS duration) |

**Tabular T01–T14 (14개)** — 입력은 S/U/T, C+S/U/T; 표준화/결측/범주형 처리 train-fit.

| ID | 모델 | 이유 | 우선 |
|---|---|---|---|
| T01 | L2 multinomial Logistic Regression | 정규화 선형 효과, 핵심 기준 | 필수 |
| T02 | Elastic-Net Logistic Regression | feature sparsity/과적합 확인 | 권장 |
| T03 | Ridge Classifier | 규제 선형 분류 기준 | 선택 |
| T04 | Shrinkage LDA | class 평균과 공분산 신호 확인 | 선택 |
| T05 | Gaussian Naive Bayes | 단순 분포 가정 기준 | 선택 |
| T06 | k-Nearest Neighbors | 이웃 투구의 동일 zone 경향 | 권장 |
| T07 | Linear SVM | 다른 선형 결정경계 | 권장 |
| T08 | RBF SVM | 비선형 feature 조합 | 권장 |
| T09 | Random Forest | 비선형 조합, feature 중요도 탐색 | 필수 |
| T10 | Extra Trees | 랜덤 트리 분할의 안정성 | 권장 |
| T11 | LightGBM | 표 형태 소표본 강력 기준 | 필수 |
| T12 | XGBoost | 규제 부스팅 독립 비교 | 권장 |
| T13 | CatBoost | 다른 부스팅 구현 확인 | 권장 |
| T14 | Small MLP | 비시계열 신경망의 표현력 | 권장 |

**Sequence Q01–Q11 (11개)** — 입력은 D/D+/R/K 중 해당 모델에 적절한 조합. C-only와 공정 비교.

| ID | 모델 | 이유 | 우선 |
|---|---|---|---|
| Q01 | DTW-kNN | 궤적 유사성 자체로 zone 분류 가능성 | 권장 |
| Q02 | Functional PCA + Logistic | 시간 궤적 저차원 요약의 예측력 | 권장 |
| Q03 | Shapelet Classifier | 국소 차별 궤적 존재 여부 | 선택 |
| Q04 | MiniRocket + Ridge | 비딥러닝 시계열 강력 기준 | 필수 |
| Q05 | Small 1D CNN | 국소 움직임 패턴 | 필수 |
| Q06 | Small TCN | 여러 길이의 시간 의존성 | 필수 |
| Q07 | Small GRU | 시간 순서의 누적 정보 | 필수 |
| Q08 | Small LSTM | 다른 순환 구조 검증 | 권장 |
| Q09 | InceptionTime (small) | 다중 시간 scale | 선택 |
| Q10 | Transformer Encoder (tiny) | 먼 시점 간 attention; 표본 부족 주의 | 선택 |
| Q11 | ST-GCN (small) | 관절 연결+시간 관계; 정확한 skeleton mapping 필요 | 선택 |

> **합계 4+14+11=29개는 모델/기준 후보의 registry 수**다. 29×8 전체 조합이 아니라 `적절한 입력×대표 모델`에 집중한다. *실험 목록에서 누락은 허용하지 않지만, 선택/고비용 모델을 모든 표본에서 억지로 실행하지는 않는다.* 각 entry는 `DONE`, `FAILED`, `BLOCKED_MISSING_DATA`, `BLOCKED_DEPENDENCY`, `SKIPPED_BY_PREDEFINED_RULE` 중 한 상태와 사유를 반드시 갖는다. 하나라도 미기재되면 연구 체크리스트 미완료다. 실패를 성능 0으로 표시하거나 허구 성능을 기입하지 않는다.

### 6.2 실험별 비교에서 꼭 제어할 것

- **E2:** `C` vs `C+S` vs `C+U` vs `C+U+T_geometry` vs `C+U+duration` vs `C+T_full`; 같은 모델/표본, fitted preprocessing 동일.
- **E3:** `D` vs `D+duration`가 핵심; 둘 다 같은 DTW path, geometry 채널, 모델 아키텍처. Duration 값은 원래 timestamp에서.
- **E4:** `D` vs `R`; 동일한 FS prefix, 투구, 지표/채널, 모델 family/탐색 예산. R에는 elapsed time·delta_t 포함; D에서도 실시간으로 오인할 요소 금지.
- **E5:** `R` vs `K`; keypoint dimension과 geometry의 차이가 있으므로 **시간 효과와 별개로 해석**. 필요하면 keypoint 정보를 geometry 채널 수와 맞춘 추가 축소 실험.
- **E6:** 앞선 실험에서 비교할 후보 입력을 사전 고정한 후 모델 계열만 변경. 최대 실험 횟수·후보 hyperparams·seed를 config에 기록.
- **Inside/outside:** 13-zone과 별도 binary classifier를 명시적으로 fit; 13-class 예측을 사후 binary로 합산한 방법을 병행할 수 있으나 두 방식을 구분하여 표시한다.

## 7. 평가 및 보고 기준

### 7.1 지표

- **주 지표:** 13-zone **Macro F1** (모든 13개 label을 고정·명시하여 계산, 부재 클래스도 기록). 최종 유의미성 주장은 단일 숫자보다 짝지은 모델 차이와 game-level 불확실성을 본다.
- **보조:** balanced accuracy, accuracy, multiclass log loss, per-zone support/recall/precision/F1, 13×13 confusion matrix, 사전 규칙 기반 game-level bootstrap paired difference.
- **Inside/outside:** binary macro-F1, balanced accuracy, log loss, class support/recall, confusion matrix; inside와 called strike 혼동 금지.
- Log loss는 확률을 제공하는 모델에서 계산. Ridge/SVM 계열은 Train/Validation 내 합법적인 calibration을 사용하거나 `not_available`을 기재한다. 임의의 hard label을 확률로 위장하지 않는다.
- 각 지표마다 split, target, cutoff, cohort, feature-set, sample count, seed, config_hash를 기록.

### 7.2 모델 선택과 통계적 해석

1. Baseline 대비 validation에서 **짝지은** Macro F1 개선과 log loss 변화, per-zone 악화/개선 확인.
2. 검증 경기는 10개뿐이므로 게임별 지표와 cluster bootstrap을 함께 보고 폭넓은 불확실성을 인정.
3. 여러 모델·표현을 반복 비교하는 validation 최적화 편향을 인정. 많은 비교 결과 중 최고 점수 하나만 내세우지 않는다.
4. 3개 이상 NN seed에서 방향이 유지되는지 확인(예: 42, 20261108, 20261109). 동일 config에 한해 검토.
5. 사전 고정된 선정 규칙: primary macro-F1, 보조 log loss, baseline 대비 일관성, 모델 규모/실행 가능성, 모델별 feature 누수 점검 통과. 임계값은 결과를 보기 전에 `configs/selection_rules.yaml`에 문서화.
6. Freeze 파일(`selection_lock.json`)에 후보/세팅/지표/validation hash/코드 commit hash 또는 git diff hash/seed 등을 기록한 후에만 E7 실행. **Test 성능을 본 다음 모델을 재선정하지 않는다.**
7. Final: frozen model 설정으로 Train+Val 53경기 재학습; fitted transforms/template 모두 53경기에서만 생성; **Test 13경기에 최초 적용.** 비교를 위해 고정 baseline도 같은 규칙으로 재학습한다.
8. Test를 본 후 문제를 발견해 결과를 수정해야 한다면 재평가 사실·원인·변경 내역을 투명하게 기록하고 confirmatory claim을 유보한다.

### 7.3 반드시 저장할 산출물

- `reports/data_audit.json`, `reports/split_support.csv`, `reports/feature_lineage.csv`, `reports/leakage_audit.md`
- `reports/experiment_registry.csv` (29개 candidate의 전 상태·불실행 사유)
- `reports/experiments_long.csv` (1행 = experiment×model×input×target×seed×split)
- `reports/metrics.csv`, `reports/per_class_metrics.csv`, `reports/paired_comparisons.csv`, `reports/game_uncertainty.csv`
- `reports/selection_lock.json`, `reports/final_test_metrics.csv`, `reports/final_conclusions.md`
- `reports/figures/` — cohort/QC, zone support, geometry+timing 원형, confusion, class recall, 모델 성능, paired-difference CI, training loss, 실패 사례 등
- `reports/run_manifest.json` — runtime/platform, Python/libraries, config, git SHA/dirty status, 원본 파일 SHA-256, timestamp, warnings, skipped models.

**Raw 대용량 자료, pose NPZ, fitted weights, 모델 체크포인트는 Git에 자동 stage하지 않는다.** 크고 민감하거나 재생성 가능한 파일은 `.gitignore`/기존 LFS 정책을 따른다. 보고서용 작은 표·그림만 크기 점검 후 커밋 후보로 포함한다.

## 8. Notebook 중심의 추천 구조

```text
analysis/rq3_modeling/
├── README.md                         # 이 문서: 연구·실험 계약
├── notebooks/
│   ├── 00_environment_and_plan.ipynb # 목적, 경로, 설치, 런타임, 실험 registry
│   ├── 01_data_split_qc.ipynb        # schema, 43/10/13, target, 누수·표본 audit
│   ├── 02_baselines.ipynb            # B0–B3
│   ├── 03_tabular_SUT.ipynb          # T01–T14, C/S/U/T, ablation
│   ├── 04_sequence_D_Dplus.ipynb     # Q01–Q11 중 해당 모델, D vs D+
│   ├── 05_real_time_R_K.ipynb       # D vs R, R vs K, padding/time check
│   ├── 06_validation_compare.ipynb   # 모든 모델/입력 비교, 선정·불확실성
│   ├── 07_final_test.ipynb           # selection_lock 검증 후 Test 단 한 번
│   └── 08_research_summary.ipynb     # RQ1→RQ2→RQ3 결론, 한계, 후속 연구
├── src/
│   ├── paths.py, io.py, schemas.py, split.py, targets.py
│   ├── lineage.py, leakage.py, qc.py, cutoff.py
│   ├── features.py, dtw_prefix.py, sequences.py
│   ├── baselines.py, tabular_models.py, sequence_models.py
│   ├── evaluation.py, statistics.py, plots.py, runner.py
├── configs/
│   ├── default.yaml, model_registry.yaml, selection_rules.yaml
├── tests/
│   ├── test_split.py, test_labels.py, test_feature_lineage.py
│   ├── test_future_leakage.py, test_dtw_train_only.py
│   ├── test_time_and_masks.py, test_paired_evaluation.py
│   └── test_registry_coverage.py
├── reports/                          # 작은 표·그림·설명 (자동 생성)
└── outputs/                          # 재생성 가능 실험 캐시 (gitignore)
```

## 9. 현재 실행 기록 (2026-11-10)

### 단계 상태

| 단계 | 상태 | 확인된 범위 |
|---|---|---|
| E0 | `BLOCKED_MISSING_DATA` | 보관된 Train manifest와 후보 v2 전달본의 스키마·해시·Train ID 연결 및 이벤트 프레임 대응을 감사했다. 고정 Validation/Test manifest와 승인/version 기록은 찾지 못했다. |
| E1–E7 | `BLOCKED_PREDECESSOR` | E0가 통과하지 않아 baseline, 모델, validation 선택 및 test 평가를 구현·실행하지 않았다. |
| E8 | `PARTIAL_REPORTING_ONLY` | 출처/데이터 감사, E0 상태 보고, 세 개의 실행된 gate/QC notebook을 준비했다. RQ3 예측 결과는 없다. |

registry의 29개 후보는 모두 `BLOCKED_MISSING_DATA`, `NOT_IMPLEMENTED`, 시도 0회다. 이는 모델이 구현되거나 시험됐다는 뜻이 아니다. 기록된 미완료 원인은 두 고정 holdout 파일(`validation_manifest_v1.csv`, `test_manifest_v1.csv`)의 부재, split 승인/version 증빙 부재, 이름이 지정된 non-affine 전달본과 후보 전달본 사이의 승인된 동일성 증빙 부재다. 임의 split이나 새 데이터를 만들지 않았다.

전체 `labels_context.csv`는 코호트 감사와 Train ID 대조를 위해 읽었다. Train 이외 target 값은 집계·기록·사용하지 않았고, Test manifest에 연결한 target 분석, 예측 및 점수는 만들지 않았다. 후보 v2 문서의 `docs/results_README.md:15,62`는 실제 원문에서 `affine_method = none` 및 `A_uncal` 표기를 확인하지만, 이것만으로 그 전달본이 사용자 확인 경로에 있는 승인된 비보정 전달본이라고 판단하지 않았다. 수신 ZIP의 Train manifest ID는 후보 v2 파일에 모두 연결됐으나, 전체 전달본의 승인된 identity가 확인된 것은 아니다.

### 감사된 자료와 해시

수신 ZIP SHA-256은 `26a8623fa1e6128e81c1b63cbd51f0651ac12d3a464f666b33e3bbc5e710b91a`, ZIP 내 `train_manifest_v1.csv` SHA-256은 `74bee1012771bdda117179a15efb9d7f82002d7a0c65bdce08031ff5363a9fc5`다. ZIP 및 저장소에서 Validation/Test manifest와 고정 split 승인/version 기록은 발견되지 않았다.

| 후보 v2 자료 | SHA-256 |
|---|---|
| `pose.npz` | `c208c224b453293117fd7cb75311639b69ea3d46b4b1f528c38234c423ad56f5` |
| `features_ts_nosmooth.npz` | `733e074526742c657a33420cadf38c2293c4ca6c7c0f56d9199d12fbeb8f03f3` |
| `feature_dictionary.csv` | `31512618fc431f433a77d2b21bef3044ca07cf17196c1939ee86ecf3abe09067` |
| `s4_events.csv` | `f246c2adee79cf5b1b71bf28187db5203232148649356c24a32fa4715d294c7a` |
| `labels_context.csv` | `245e800b18631cd3437a1f59f38279a4e498595a2870d6734594291e97328df7` |
| `docs/results_README.md` | `ca9a31132982134f0d655cee6c8fce35dbac2d3ee84bdeb25f9f337ef70be91d` |

현재 감사에서 label video ID와 pose/framewise-feature ID를 교집합한 feature cohort는 1,622 pitch / 66 distinct games(`game_pk` 기준)로 계산됐다. Train 고정 manifest는 1,040 pitch / 43 games다. 모든 Train pitch가 labels, events, pose, unsmoothed framewise features의 ID에 연결됐다. Train 13-zone raw label 매핑은 1,040/1,040 일치한다. PKH 원본 프레임·시각 매핑은 1,040/1,040이며, FS 프레임 매핑은 값이 있는 1,012/1,012와 일치하고 28개 Train pitch에는 FS 값이 없다. Validation/Test 수치나 class support는 계산하지 않았다.

Feature dictionary 직접 필드는 검토했지만 recursive lineage를 검증할 완전한 의존성 그래프는 없다. 미래 모델링 시 13개 `speed`/`angular_velocity` framewise 그룹은 제외하거나 FS prefix 안에서 causal하게 재계산해야 한다. 현재 코드의 leakage 검사들은 standalone contract helper 범위뿐이며, 실행 모델 pipeline에 연결되지 않았다. `dtw_prefix.py`는 template ID가 Train 범위인지 검사하는 helper이고 실제 DTW 또는 template fitting을 구현하지 않았다.

### Notebook·검증 기록

현재 생성·실행한 노트북은 `00_environment_and_plan.ipynb`, `01_data_split_qc.ipynb`, `02_baselines.ipynb`다. 마지막 파일은 이름과 달리 gate-only이며 baseline을 구현하지 않았다. 01은 Train-only zone support와 event mapping QA 그림 두 개를 출력한다. E0 차단 상태이므로 03–08은 placeholder로 만들지 않았다. `reports/notebook_execution.json`은 실행 환경·셀 수·오류 수를 기록한다.

`nbformat`/`nbclient`은 사용 가능한 환경에서 찾지 못했다. `pip install --target /private/tmp/rq3-notebook-deps nbformat nbclient ipykernel matplotlib` 설치 시도는 PyPI 연결에서 `nodename nor servname provided, or not known` 오류로 실패했다. 대신 설치된 `jupyter_client`의 Python 3.12 환경에서 JSON 노트북 code cell을 새 로컬 kernel로 순차 실행하고, 오류 없이 출력과 그림을 노트북에 저장했다. 전체 E0 검사 24개는 pytest로 통과했다.

감사·pytest Python 환경에는 Python, `numpy`, `pandas`, `PyYAML`, `pytest`가 필요하다. Notebook runner/kernel 환경에는 `jupyter_client`, `ipykernel`, `matplotlib`, `IPython`이 필요하다. 이번 실행은 서로 다른 환경을 사용했다: 감사·pytest는 Python 3.13.13 (`numpy 2.4.6`, `pandas 2.3.3`, `PyYAML 6.0.3`, `pytest 8.4.2`), 노트북은 Python 3.12.13 (`jupyter_client 8.10.0`, `matplotlib` 설치 환경)이다. `reports/run_manifest.json`과 `reports/notebook_execution.json`에 각각 실행 정보를 기록했다.

저장소 루트에서 재실행하는 명령:

```bash
AUDIT_PYTHON="/path/to/python-with-numpy-pandas-pyyaml-pytest"
NOTEBOOK_PYTHON="/path/to/python-with-jupyter-client-ipykernel-matplotlib-ipython"
PYTHONPATH=analysis/rq3_modeling/src "$AUDIT_PYTHON" analysis/rq3_modeling/scripts/run_e0_audit.py \
  --delivery-root "$TIMESERIES_RQ3_DELIVERY" \
  --split-archive "$TIMESERIES_RQ3_SPLIT_ARCHIVE"
"$AUDIT_PYTHON" analysis/rq3_modeling/scripts/build_e0_notebooks.py
"$NOTEBOOK_PYTHON" analysis/rq3_modeling/scripts/execute_e0_notebooks.py --timeout 120
"$AUDIT_PYTHON" -m pytest analysis/rq3_modeling/tests -q
```

`TIMESERIES_RQ3_DELIVERY`는 확인을 위해 감사한 후보 전달본 경로이고 `TIMESERIES_RQ3_SPLIT_ARCHIVE`는 수신 ZIP 경로다. 감사 명령은 read-only source audit이며 모델 학습/예측을 하지 않는다. Validation/Test split과 승인/identity 증빙이 확보되어 E0 전체 gate가 통과하기 전에는 다음 단계 실험을 실행하지 않는다.

**왜 Notebook + .py 혼합인가?** Notebook은 결과를 바로 눈으로 보고 교수님께 설명하기 좋다. 하지만 모델/전처리 함수를 여러 Notebook 셀에 복붙하면 재현·디버깅·누수 점검이 어려워진다. 공통 코드는 `src/`로 분리하고 Notebook에는 Markdown 설명·설정·실행 호출·표/그림만 배치한다. `.ipynb`는 저장 전 커다란 DataFrame/배열 출력·민감정보·실수로 포함된 Base64 이미지를 점검한다. 짧은 핵심 그림은 저장 가능하되 원시 대용량 결과는 별도 파일에 둔다.

## 9. 순차 실행 프로토콜 — 각 단계 산출물 없으면 다음 단계 금지

```text
00 환경/계획 점검
  ↓ (최신 delivery와 split 모두 있음)
01 데이터·QC·누수 검증
  ↓ (test_split / future_leakage / prefix mapping 통과)
02 Baselines (B0–B3)
  ↓ (13-class와 확률 평가 통과)
03 Tabular S/U/T (T01–T14 구현·순차 실행)
  ↓ (same-cohort, target/seed/config별 결과 자동 저장)
04 D / D+ 시계열 (Q01–Q11 후보 등록·실행 상태 기록)
  ↓ (FS prefix-only DTW 및 원래 duration 검증)
05 R / K 시계열 및 정렬/채널 대조
  ↓ (timestamp/delta_t/masks 및 비교 공정성 검증)
06 Validation 비교·game-bootstrap·selection freeze
  ↓ (결과 해석·성능/복잡도/안정성 검토, freeze 파일 생성)
07 최종 Test (독립 13경기, 단 한 차례)
  ↓
08 최종 보고·README 상태 갱신·Git cm 브랜치 local commit
```

각 Notebook은 **위에서 아래로 새 커널에서 실행 가능해야 한다.** `nbclient`로 실행 검증하고, PNG+CSV+JSON을 자동 저장한다. `run_all.py --stages 00-06`/`--final-test` 같은 CLI 래퍼가 있으면 순차 자동화가 가능하지만, 결과 해석은 Notebook에서 할 수 있어야 한다. Config로 CPU/GPU(Mac MPS/CUDA/CPU)를 자동 인식하고 NN 크기·학습 예산을 제한한다. `STOP_ON_FAILURE`를 활성화해 critical 단계 실패 시 다음 단계를 수행하지 않는다.

### 9.1 실행 예시 (Codex가 구현 후 실제 실행 명령으로 교체)

```bash
# 저장소 루트에서
python -m pytest analysis/rq3_modeling/tests -q
jupyter lab analysis/rq3_modeling/notebooks
# 각 notebook에서 Run All, 결과는 reports/에 저장
# 자동 실행 명령은 실제 구현된 entrypoint만 README에 작성한다.
```

## 10. 모델 실행량·중단 기준

- 29개 registry entry는 전부 등록하고 구현·실행·skip·fail 상태를 명시한다. 성능이 약할 때도 결과를 숨기지 않는다.
- **필수/권장 모델**은 라이브러리·스키마·시간 예산 내에서 빠짐없이 시도한다. 고비용 선택 모델(Q03/Q09/Q10/Q11 등)은 사전 기준(특징 매핑, 시퀀스 유효 수, 앞선 모델에서 반복적 개선, 계산 자원)에 따라 수행하거나 이유를 기록한다.
- 모델 비교의 공정성 유지를 위해 먼저 작고 동일한 후보 hyperparameter 수(예: 모델당 ≤12 trial), 1차 seed 1개로 스크리닝, 유망 NN 후보만 3 seed로 확인한다. 우승자만 무제한 튜닝하지 않는다.
- DL은 **현재 작은 표본에 필수 아님**. 복잡한 모델은 기본형의 성능과 일정 개선이 없으면 그 한계를 보고하는 쪽으로 우선한다.
- 어느 실험이든 데이터 없는 상태에서 성공/정확도/그래프를 만들어내면 안 된다. 테스트용 합성 데이터는 `SYNTHETIC_SMOKE_TEST`로 라벨링하고 본 결과와 완전 분리.

## 11. 결과 해석을 위한 판정표

| 관찰 | 해석할 수 있는 것 | 해석하면 안 되는 것 |
|---|---|---|
| C+Pose > C | 2D 동작의 추가 예측 신호 가능성 | 모든 pitcher·실전 시스템에서 성립 |
| U > S | 여러 관측 frame 요약의 추가 가치 가능성 | 시간 순서 자체가 중요함 |
| T > U | 변화량/시간 요약의 추가 가치 가능성 | 실제 duration이 원인이라고 단정 (duration ablation 필요) |
| D+ > D | 실제 time feature의 추가 예측 가치 가능성 | DTW 전체가 잘못됨 |
| R > D | 실제 시간축 표현의 장점 가능성 | DTW가 정보량을 무조건 파괴함 |
| K > R | keypoint가 geometry 요약보다 유리할 가능성 | 3D가 반드시 우수함 / 순수한 timing 효과 |
| 전부 C와 비슷 | 현재 관측·표본·모델에서 추가 신호 미확인 | 동작–위치 관계가 존재하지 않음의 증명 |

**여러 투수/3D 확장:** Cole 고정 Test 완료 후 별도 후속 프로토콜을 작성한다. 여러 투수는 동일 pipeline/유효 표본/카메라·팔 방향을 점검한 뒤 비교하고, 3D는 단일 2D 방송영상의 깊이 불확실성·추정 모델 bias를 인정한다. 현재 테스트 데이터에 맞춰 전처리를 무제한 재설계하지 않는다.

## 12. 완료 정의(Definition of Done)

- [x] `cm` 로컬 브랜치에서 작업 확인; checkout 전 `main`, clean working tree, local `cm` branch 존재 상태를 기록
- [ ] 최신 v2 자료 + 전체 43/10/13 split 파일 실제 확인 및 hash 기록
- [x] helper-level QA 테스트 실행: 중복 ID, label mapping, FS prefix, post-FS dependency, pre-pitch context, train-only fitting scope, time/mask, paired comparison
- [ ] E0–E7 실험 코드와 E0–E6 validation 결과(실행 가능 범위) 및 E7 일회 평가
- [x] **29개 모델 registry**에 각각 상태·미실행 사유 기재 (모두 `BLOCKED_MISSING_DATA`, 미구현, 시도 0)
- [ ] 13-zone과 inside/outside의 baseline, per-zone 지표, 원인 분리 ablation 및 CI 출력
- [x] E0 그림·표·환경·source hash·직접 feature dictionary metadata·Train QC 제외 사유 저장 (모델 seed와 recursive lineage는 미생성/미검증)
- [x] README의 실제 실행 방법, 완료/미완료, 결과 해석과 한계 갱신
- [x] `.ipynb`의 Markdown과 그래프를 사람이 읽을 수 있게 정리하고 전체 code cell 순차 실행 확인
- [ ] stage 대상 검증(`git diff --cached --stat`), 대용량/raw 데이터 제외
- [ ] **`cm` 브랜치에 로컬 commit 완료** (`git commit ...`)
- [x] **`git push`, PR, remote 변경은 하지 않음**

> **진행 현황 체크:** 체크된 항목은 이번 E0 감사 범위에서 실행·기록된 작업이다. E0가 차단되어 E1 이후의 구현과 성능 결과는 없으며, stage 검토와 local commit은 아직 수행하지 않았다.
