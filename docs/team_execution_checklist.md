# 팀 작업 체크리스트

> 2026-11-06 기준. **담당자별 다음 작업과 전달할 결과**를 확인하는 목록이다. 수식·feature 후보와 선택 근거는 [설계 설명](project_design_detailed.md), camera·pose·zone 품질과 평가 독립성의 점검 절차는 [측정 품질·평가 계획](measurement_quality_and_evaluation_plan.md), 구현 현황은 [AI handoff](AI_HANDOFF_project_design.md)를 참고한다. 체크박스는 완료 결과를 확인한 뒤에만 표시한다. 빈 칸은 작업을 시작하지 않았다는 뜻이 아니라 **완료 여부를 아직 확인하지 못했다**는 뜻이다.

**작업 기준:** 기존 `preprocess/`·`analysis/` 코드와 README는 **현재 구현된 내용**을 설명한다. 코드가 [합의된 연구 원칙](project_design.md)과 다르다면, 코드를 실행했다는 이유만으로 설계에 따른 작업이 끝났다고 표시하지 않는다. 실제 데이터를 확인해 차이를 해결한다. affine 방식·feature/QC cutoff·DTW 기준·모델처럼 **아직 정하지 않은 사항은 담당자가 pilot으로 비교해 결정**한다. 특히 날짜 grouping, 원본 17관절·timestamp 보존, 전체 구간 DTW의 pre-release 재사용, `BR*` 해석을 먼저 확인한다. 연구 원칙을 바꿔야 한다면 근거를 기록하고 팀과 합의한다.

## 담당과 현재 상태

| 순서 | 작업 | 담당 | 상태 | 완료 결과 링크 |
| --- | --- | --- | --- | --- |
| 0 | Keypoint 정규화, 원본 시계열·DTW mapping 보존 | 준호 | 확인 전 | — |
| 1 | 포심 feature bank와 모델 입력 형태 만들기 | 준호 | 확인 전 | — |
| 관문 | RQ3 평가용 game split 고정 | 창민, 준호가 ID/label audit 제공 | 확인 전 | — |
| 2 | RQ1 motion consistency | 지혜 | 확인 전 | — |
| 3 | RQ2 motion–location association | 지혜 | 확인 전 | — |
| 4 | RQ3 classifier modeling | 창민 | 확인 전 | — |

**진행 표시 방법:** 상태를 `확인 전 → 진행 중 → 검토 중 → 완료` 순서로 바꾼다. `완료 결과 링크`에는 산출물 경로를 적는다. 결과가 설계와 다르다면 비교 결과와 이유를 [AI handoff의 결정 기록 양식](AI_HANDOFF_project_design.md#설계-결정-기록-양식)에 남겨 팀에 공유한다.

## 0. 정규화·원본 시간축 보존 — 준호

**먼저 할 일:** 새로 전달받을 코호트의 경로와 버전을 확인한다. 고유 `pitch_uid`·`video_id`·`game_pk`, 포심 수, 원본 keypoint/timestamp 파일이 있는지도 살핀다. 약 3,000개는 확보 목표이며, 현재 checkout의 추출 예시 100개와 기존 Cole 전처리 완료본이 새 코호트와 같은 자료인지는 확인되지 않았다.

- [ ] 원본 full-FPS **17개 keypoint**의 `(x, y, confidence)`, 원래 `timestamp`·frame index와 정제 12개 관절을 `pitch_uid`/`video_id`로 연결한다. 원본을 별도 위치에 둔다면 경로·버전·무결성 확인값을 남긴다.
- [ ] 정제·보간 mask, 이벤트의 원래 시각과 QC, PKH 골반 원점, 투구별 고정 몸통 scale, `A_uncal`/보정 `A`와 transform을 저장한다.
- [ ] DTW 기준 투구·정렬 구간·path의 index 의미·aligned frame과 원본 frame/time의 대응을 저장한다. 몇 투구를 골라 **정렬 전 원본 시계열과 실제 시간축을 다시 찾을 수 있는지** 확인한다.
- [ ] Game/view 단위 affine에서 `none`과 stance 기반 보정 등을 같은 투구에 적용해 비교한다. 카메라 차이가 줄더라도 같은 game 안의 투구별 차이까지 사라지지 않는지 확인한다. 채택 근거를 기록하고 `game_pk`를 기본 game ID로 검증한다. 값이 없거나 충돌할 때만 날짜 proxy를 검토한다.

**지혜·창민에게 넘길 것:** 투구별 manifest(`pitch_uid`, `video_id`, `game_pk`, 제외 사유), 원본/정제/정규화/DTW 결과를 연결하는 정보, 좌표계·event·QC·affine 선택 기록. 손목 속도로 추정한 `BR*`는 실제 ball release가 아닌 proxy로 표시한다.

## 1. 공통 feature bank — 준호

- [ ] 정규화한 keypoint 좌표와 계산 가능한 2D geometry 후보를 **모두** 만든다. [AI handoff의 후보 목록](AI_HANDOFF_project_design.md#4-candidate-registry-계산할-feature의-범위)에 있는 선행연구 feature와 이 프로젝트의 relative geometry·변화량·timing·협응 후보를 검토한다.
- [ ] 각 feature의 수식, 관절, 단위, 좌표계(`A`/`A_uncal`), 원본/정렬 시간, 유효 mask, 계산 가능 시점(`available_at`), 근거·QC를 registry에 적는다. 계산이 불가능하거나 불안정한 후보도 이유를 남긴다.
- [ ] `pitch × aligned time × feature` 형태의 시계열과 `pitch × feature summary` 형태의 모델 입력을 모두 만든다. 실제 event duration은 **원래 timestamp**, DTW timing은 원본 시간으로 되돌린 time map/warp summary에서 계산한다.
- [ ] RQ3용 pre-release 후보는 cutoff 이전 frame만 사용하는 variant로 구분한다. 전체 투구로 만든 DTW path의 앞부분을 잘라 pre-release 입력으로 쓰지 않는다. Reference·평균 궤적·scaling처럼 데이터에서 추정하는 값은 RQ3 학습 game 안에서 다시 계산할 수 있게 한다.
- [ ] 결측·보간·비정상 jump, feature coverage, game/view별 안정성을 요약한다. 대표 투구는 그림으로도 확인한다. 최종 feature는 RQ별 결과와 품질을 보고 고르므로 이 단계에서 후보를 모두 제외하지 않는다.

**지혜·창민에게 넘길 것:** 공통 feature bank와 registry, framewise/투구별 summary, QC·제외 표, 재계산 방법과 예시 몇 가지. `zone`과 투구 결과에서 나온 값은 입력 feature에 넣지 않는다.

## 관문. RQ3 평가용 game을 먼저 고정 — 창민

**진행 시점:** 준호가 `pitch_uid`–`game_pk`–`zone_source_raw` 연결과 game별 13-zone 분포를 확인한 직후다. **지혜가 zone label로 RQ2 관계를 탐색하기 전에** 마쳐야 한다. RQ1의 label 없는 기술 분석은 먼저 진행해도 된다.

- [ ] `game_pk` 기준으로 RQ3 training/validation과 held-out game을 정하고 ID, game별 투구·zone 수, 선택 이유를 기록한다. 같은 투구의 복수 영상은 서로 다른 split에 놓지 않는다.
- [ ] 학습 game에 없는 zone과 평가 game에 없는 zone을 확인한다. 13-zone label 매핑 방식과 support가 0인 class를 지표에서 처리하는 규칙을 평가 전에 정한다.
- [ ] RQ2 결과로 RQ3 feature·cutoff를 정할 때는 **학습 game의 RQ2 결과만** 사용한다. Held-out game의 label이나 성능을 보고 선택을 바꿨다면 독립 평가로 볼 수 없다. 새 평가 game을 확보하거나 exploratory 결과로 표시한다.

**지혜·창민에게 넘길 것:** 고정된 split manifest와 label 사용 범위. Split의 구체적인 비율과 game 수는 실제 자료의 class/game 분포를 보고 정한다.

## 2. RQ1: motion consistency — 지혜

- [ ] Feature별로 정렬된 각 시점의 평균·분산 또는 SD·유효 투구 수를 그래프로 그리고, phase별로 요약한다. 단위가 다른 feature의 원분산을 한 숫자로 합치지 않는다.
- [ ] 같은 game 안의 투구별 차이와 game 간 평균 차이를 구분한다. **Game마다 같은 비중을 주어 요약한 값을 주 결과**로 삼고, 투구 수로 가중한 결과는 sensitivity analysis로 비교한다.
- [ ] 원래 timestamp에서 event duration·tempo의 변동을 따로 분석하고, 필요하면 관절 간 협응과 손목 궤적의 안정성을 확인한다.
- [ ] 미리 정한 phase 간 차이는 game별 paired contrast와 game 단위 bootstrap confidence interval로 확인한다. 분산이 갑자기 커진 지점은 event/DTW 오차와 결측, camera/view 변화, `A`와 `A_uncal`의 결과를 비교한 뒤 해석한다.

**RQ2로 넘길 것:** 신뢰할 수 있는 feature·phase와 선택 근거, 투구별 대표 궤적에 대한 **signed deviation**과 거리, 실제 timing 편차, QC·game·camera 정보. 분산이 큰 구간뿐 아니라 위치와 관련될 수 있는 안정적인 후보도 남긴다. RQ3에 쓸 대표 궤적은 training game에서 다시 계산한다.

## 3. RQ2: motion–location association — 지혜

- [ ] `zone_source_raw`의 번호 체계를 확인하고 원본과 분석용 13-zone label을 함께 보존한다. 안쪽 9개 zone의 대표 중앙점은 보조 방향 분석에 사용하며 **실제 공 좌표가 아니다**. 바깥 4개 zone에는 임의의 중앙점을 만들지 않는다.
- [ ] **주 분석 후보:** 같은 zone으로 간 투구 쌍과 서로 다른 zone으로 간 투구 쌍의 motion distance를 비교한다. 먼저 같은 game 안에 비교 가능한 zone이 있는지 확인한다. 한 투구가 여러 쌍에 반복해서 포함되는 의존성도 분석에 반영한다. Game 안의 투구 단위 label permutation과 game 단위 bootstrap을 우선 검토한다.
- [ ] **보조 분석:** 대표 궤적에 가까운 투구일수록 zone 분포가 한곳에 더 모이는지 살핀다. signed deviation의 방향이 안쪽 zone의 좌우·상하 위치와 관련되는지도 확인한다. Context·camera/QC의 영향을 살피고, 여러 관절·구간을 탐색했다면 다중비교를 다룬다.
- [ ] 효과크기·confidence interval·game별 결과를 보고한다. 실패한 비교도 기록한다. 관측 zone의 연관성을 **의도한 목표 위치에 대한 제구 정확도나 인과관계**로 해석하지 않는다.

**창민에게 넘길 것:** RQ3 training game에서 찾은 zone 관련 feature·phase·cutoff 후보와 근거, 불안정한 후보와 QC 문제. 전체 자료의 RQ2 결과는 설명용으로 구분한다. RQ3의 독립 평가용 feature를 선택하는 데 사용하지 않는다.

## 4. RQ3: classifier modeling — 창민

- [ ] 주 target은 **13-zone**, 보조 target은 zone 안/밖으로 정한다. 먼저 **회고적 pre-release**를 평가한다. Online 예측은 결과와 입력 계산 가능성을 확인한 뒤 확장한다. `BR*`와 실제 release event의 정의·품질도 확인한다.
- [ ] 학습 game 안에서 cutoff 후보, feature group, QC 기준과 모델 복잡도를 고른다. 예측 시점 이후 frame, 최종 zone/결과, 투구 ID·game ID를 입력에 넣지 않는다.
- [ ] 같은 cutoff·투구·game split에서 **S: 한 frame static → U: 순서 없는 여러 frame 요약 → T: 변화량·duration 등의 temporal summary → Q: 순서 있는 sequence**를 비교한다. Frequency prior와 투구 전 context-only를 기준으로 pose-only/context+pose도 비교한다.
- [ ] Regularized multinomial logistic regression과 tabular tree ensemble부터 시작해 작은 sequence model과 비교한다. Transformer는 유효 표본·game 수와 앞선 결과가 뒷받침될 때 검토한다.
- [ ] 최종 선택을 마친 뒤 held-out game에서 평가한다. 13-zone macro-F1을 주 지표 후보로 검토하고 zone별 support/recall, confusion matrix, log loss, game별 성능을 보고한다. 같은 평가 투구에서 나타난 static–temporal 차이와 game 단위 불확실성도 제시한다. 해당 class가 없는 fold를 임의로 제외하지 않는다.

**팀에 공유할 것:** 입력·cutoff·split·선택 근거를 적은 비교표, 모델별 성능과 불확실성, static 대비 temporal 입력의 추가 가치에 대한 결론과 한계. Online 예측과 다른 투수로의 확장은 후속 연구 후보로 구분한다.

## 진행 상태 갱신

- [ ] 각 단계의 산출물 링크와 상태를 위 표에 갱신한다. 다음 담당자가 실제 파일을 보고 결과를 재현할 수 있는지도 확인한다.
- [ ] Affine, DTW 기준, feature QC, RQ2 주 검정, RQ3 cutoff·지표처럼 결과를 바꾸는 선택은 **후보 → 비교 자료/기준 → 결과 → 채택 이유 → 남은 한계** 순서로 기록해 팀에 공유한다.
- [ ] 데이터나 실험 결과에 따라 설계가 바뀌면 [설계 요약](project_design.md), [설계 설명](project_design_detailed.md), [AI handoff](AI_HANDOFF_project_design.md), 관련 README에서 서로 맞지 않는 설명도 함께 고친다.
