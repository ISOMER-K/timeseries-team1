# Pose·zone 측정 품질과 RQ 평가 계획

> **상태:** 2026-11-06 기준 설계. 새 Gerrit Cole 포심 코호트의 실제 파일·유효 투구 수·game 수·zone 분포는 아직 확인하지 못했다. 아래는 검증을 **어떻게 수행하고 무엇을 근거로 해석할지** 정한 계획이며, 검증 완료 기록이 아니다. 구체적인 표본 수와 QC threshold는 자료를 받은 뒤 pilot 결과와 제외되는 투구 수를 보고 정한다.

이 문서는 발표에서 받은 camera 변화, occlusion, pose-estimation error, pitch-location label, train/test game 분리와 한 투수 결과의 적용 범위에 관한 질문에 답한다. 연구 질문과 작업 순서는 [설계 요약](project_design.md), 방법의 이유는 [설계 설명](project_design_detailed.md), 구현 계약과 metadata 필드는 [AI handoff](AI_HANDOFF_project_design.md), 담당별 할 일은 [팀 작업 체크리스트](team_execution_checklist.md)를 따른다. 코드나 현재 자료가 이 계획을 이미 충족한다는 뜻은 아니다.

## 먼저 구분할 세 가지

| 구분 | 확인할 것 | 이 자료만으로 확인할 수 없는 것 |
| --- | --- | --- |
| **Pose 측정 품질** | 관절이 관측되는 비율, 가림·추적 실패·비정상적인 jump, camera·정규화 방식에 따른 결과 변화 | 독립적인 관절 GT가 없으므로 keypoint의 절대 pixel 오차나 3D anatomical angle의 정확도 |
| **Location label 신뢰성** | `zone_source_raw`가 어느 투구·원 출처에 연결됐는지, 번호 변환·결측·충돌 | 실제 `plate_x/plate_z`가 확인되지 않은 상태에서 공의 연속적인 통과 좌표 또는 의도한 목표 위치 |
| **RQ 결과의 재현성** | 품질 조건·game·camera가 달라져도 RQ1–RQ3의 주요 결과가 유지되는지, 새로운 game에서의 예측 성능 | 한 투수의 여러 game만으로 다른 투수에 대한 일반화 |

**용어를 정확히 쓴다.** Confidence와 QC 통과는 keypoint accuracy의 GT 검증이 아니다. Overlay를 눈으로 확인하는 것도 정확한 관절 좌표 annotation이 아니다. Zone 원 출처와의 일치 검사는 *label 연결·변환*의 오류를 찾는 절차이지 실제 공 위치를 독립적으로 다시 측정하는 절차가 아니다. RQ3 성능은 검증된 **관측 13-zone label**에 대한 성능으로 보고한다. 2D 영상 angle이 반복 측정에서 안정적이더라도 3D 관절각과 같다고 볼 수는 없다. [2D pitching video validity 연구](https://pubmed.ncbi.nlm.nih.gov/27705057/)

## 검증 순서와 기록할 결과

1. **코호트 audit:** 자료 버전, 고유 pitch/video/game 수, 포심 수, 원본 시계열·zone label·camera/QC 필드의 접근성을 확인한다. 중복·결측·충돌을 표로 남긴다.
2. **Pilot과 평가용 game 고정:** 여러 game/view와 품질 수준의 사례로 camera·pose·event/DTW를 점검한다. RQ2의 zone 결과를 RQ3 feature·cutoff 선택에 사용할 가능성이 있다면, **zone 관계를 탐색하기 전에** RQ3의 held-out game을 고정한다.
3. **측정 품질 비교:** 아래 camera·occlusion·pose 점검 결과를 바탕으로 사용할 관절·구간·보정·QC 규칙을 결정하고 제외 투구 수를 기록한다. RQ3 관련 선택은 training game 내부에서만 확정한다.
4. **RQ별 안정성 확인:** 정해진 기준의 주 결과와 보정 전/후·QC 기준·camera별 결과를 함께 보고한다. RQ3는 고정된 held-out game을 최종 선택 뒤 평가한다.

### 1. Camera 변화와 affine 보정

`game_pk`는 투구의 경기 소속과 train/test 분할에 사용한다. **같은 game이라도 broadcast view가 바뀔 수 있으므로**, `camera_view`, 출처·review flag, shot/scene-cut 기록을 대조한다. View 정보가 불확실하거나 투구 중 장면이 바뀐 사례는 따로 표시한다. Game grouping을 유지하더라도 affine의 적합 단위는 pilot에서 game 또는 view로 판단할 수 있다.

같은 투구 집합에서 보정 없음(`A_uncal`)과 stance 기반 game affine 후보를 비교한다. 동작 시점까지 anchor로 쓰는 방식은 추가 후보로 둔다. 비교할 결과는 다음과 같다.

- **Camera 차이 감소:** transform 적합에 사용하지 않은 관절·frame에서도 game/view에 따른 일관된 offset이 줄어드는가?
- **실제 동작 보존:** 같은 game 안 투구별 궤적·주요 angle·구간별 변동이 지나치게 사라지지 않는가? RQ1 분산이 가장 작아지는 방식이라는 이유만으로 채택하지 않는다.
- **변환의 타당성:** Skeleton overlay, 좌우 뒤집힘, 과도한 늘어남·기울어짐, 적용 실패 game 비율은 어떤가? Game/view별 결과와 보정 전 결과를 함께 제시한다.

판단 기준이 충돌하거나 보정 효과가 anchor에만 국한되면 `A_uncal` 또는 적용 가능한 game/view만의 결과를 주 분석으로 검토하고 이유를 남긴다. **Affine은 3D camera 시점을 복원하지 않는다.** 다른 game의 실제 투구 동작 차이도 camera 차이와 섞여 있을 수 있다. RQ3에서 *평가 game의 pose를 모아 그 game의 affine을 새로 적합*했다면 test 입력이 보정에 사용된 transductive 설정이다. 이를 새로운 game에 별도 보정 없이 적용한 결과와 구분해 기록한다. Camera 조건과 가림은 학습된 keypoint 검출 자체에도 영향을 줄 수 있다. [Camera와 markerless keypoint 검출 연구](https://pmc.ncbi.nlm.nih.gov/articles/PMC13378133/)

### 2. Occlusion·추적·pose-estimation error

**전체 frame을 사람이 좌표 annotation하지 않는다.** 원본 17관절의 confidence와 처리된 12관절의 `valid`/`interpolated` mask를 연결하고, 제공된 throwing-arm confidence/contiguous-valid 비율, out-of-bounds, 관절 jump, bone-length anomaly, tracking switch, scene-cut 등의 QC 기록을 확인한다. 이 값들은 **오류 의심 신호**다. 투구 중 2D로 보이는 bone length 자체도 투영 때문에 달라질 수 있으므로 변화량을 곧바로 GT 오차로 환산하지 않는다.

| 확인할 단위 | 보고할 값 또는 사례 |
| --- | --- |
| 관절 × 구간 × game/view | 유효·저신뢰·보간 frame 비율, 연속 결측 길이. Throwing arm과 FS/BR* 근처를 별도로 표시 |
| 투구·game | 추적 전환·비정상 jump·장면 전환 의심 투구 수, QC 기준별 유지/제외 수와 제외 이유 |
| Zone 분포 | QC 제외 전후 game·zone의 표본 분포. 특정 위치 범주만 많이 빠져 selection bias가 생기는지 확인 |
| Feature | 계산 가능한 투구 비율, 불안정한 분모·angle jump·이벤트 불확실성, `A`/`A_uncal` 차이 |

가능한 경우 영상 또는 pose overlay의 **소규모 시각 점검**을 더한다. Game/view·동작 구간·QC 수준을 가로지르는 *무작위 표본*과 QC가 의심한 *위험 표본*을 구분해 뽑는다. 관절 좌표를 새로 찍지 않고, `정상으로 보임 / 가림으로 판정 곤란 / 명백한 관절 혼동·추적 실패 / 장면 오류` 정도를 기록한다. 무작위 표본은 QC가 놓친 명백한 실패를 살피고, 위험 표본은 실패 유형을 찾는 용도다. **위험 표본에서 발견한 비율을 전체 코호트의 실패율로 일반화하지 않는다.** 점검할 영상·frame 수는 접근 가능 자료와 game/view 분포를 보고 미리 정한다. 영상 접근이 어렵고 기존 QC 이미지 일부만 볼 수 있다면 그 범위를 명시한다.

주 결과와 다음 대안을 비교하는 *sensitivity analysis*를 계획한다: 기본 QC 대 더 엄격한 QC, 보간 포함 대 제외, `A` 대 `A_uncal`, camera/view별 분석. 이때 **같은 투구 집합에서 계산법만 바꾼 차이**와 **QC로 투구 집합 자체가 달라진 차이**를 분리해 제시한다. RQ1의 분산 위치, RQ2의 효과 방향·크기, RQ3의 동일 평가 투구에서의 static–temporal 차이가 특정 저품질 구간에서만 나타나면 주장을 좁힌다. 자동 QC가 통과했다는 이유만으로 실제 keypoint accuracy 수치를 보고하지 않는다.

### 3. Event와 DTW가 timing 결론에 미치는 영향

현재 `BR*`는 손목 속도 기반 release proxy이며, 새 추출본에 보고된 `release_event_*`도 정의·시간 기준·manual review 상태를 확인해야 한다. Onset/PKH/FS/BR*의 실패·불확실성과 game/view별 차이를 기록한다. 일부 overlay로 event가 동작의 대략적인 위치에 있는지 점검할 수 있지만, 실제 ball release의 frame 정확도를 검증한 것으로 부르지 않는다.

DTW 기준 투구·path의 반복/건너뜀·양끝 절단·이벤트 대응 오차를 보고하고, 품질이 다른 기준 투구 또는 event/linear alignment에서 RQ1의 변동 구간이 유지되는지 비교한다. **원래 timestamp의 event duration과 DTW time map**을 함께 남긴다. 정렬 축의 frame 번호를 실제 시간으로 해석하지 않는다. RQ3의 pre-release 입력에는 전체 투구로 계산한 DTW path의 앞부분을 재사용하지 않는다. 자세 변동이 특정 정렬법에서만 커지면 실제 동작 차이로 단정하지 않는다.

### 4. Pitch-location label의 신뢰성

먼저 `pitch_uid`가 고유 투구를 가리키는지, `video_id`/`video_asset_id`가 그 투구에 몇 개 연결되는지 확인한다. `game_pk`, `play_id`, 타석·투구 번호, 투수·타자 ID와 `identity_method`/`identity_evidence_json`을 대조해 `zone_source_raw`가 **맞는 투구**에 붙었는지 검토한다. 원 출처 기록에 접근할 수 있으면 출처가 불확실하거나 충돌하는 사례를 우선 대조한다. Join 성공률·중복·누락·충돌·제외 이유를 남긴다.

`zone_source_raw`가 Picklebot의 `0–12`인지 Savant의 `1–9, 11–14`인지 확인해 **한 번만 변환**하고 원본과 분석용 `zone_id`를 모두 보존한다. `pitch_result_source`의 called strike/ball은 zone 안/밖과 다른 결과다. 안쪽 9개 zone의 명목상 중앙점도 실제 `plate_x/plate_z`가 아니다. Savant는 `zone`을 포수 시점에서 공의 홈플레이트 통과 위치 범주로 설명한다. [Statcast CSV 설명](https://baseballsavant.mlb.com/csv-docs)

원 출처와의 대조가 성공해도 그것은 **join·label 코딩의 확인**이다. 실제 공 위치의 독립 GT를 얻은 것은 아니다. 원 출처 기록에 접근할 수 없거나 여러 기록이 충돌하면 해당 투구를 검토·제외 대상으로 표시하고, 확인 가능한 표본의 범위를 보고한다. 영상에서 zone을 사람이 다시 정밀하게 판정하는 작업은 현재 필수 검증으로 두지 않는다.

### 5. Train/test 독립성과 RQ3 예측 평가

Data audit 후 `game_pk`를 검증해 `game_group_id`의 기본값으로 삼는다. 누락·충돌 때만 근거를 확인한 날짜 proxy를 검토한다. Group split manifest에는 `pitch_uid`, 모든 관련 `video_id`, `game_group_id`, train/validation/held-out 배정과 제외 이유를 남긴다. **같은 game의 투구와 같은 투구의 복수 영상은 서로 다른 분할에 들어가지 않는다.** 복수 영상을 독립적인 투구 표본으로 중복 계산하지도 않는다. Split 직후 game ID·pitch UID 교집합이 비어 있는지 확인하고 결과를 기록한다. Grouped split은 같은 group이 학습과 평가 양쪽에 놓이는 일을 막기 위한 방법이다. [Scikit-learn grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html)

RQ1은 전체 코호트의 label 없는 기술 분석을 할 수 있다. 그러나 RQ2의 zone 결과를 RQ3 feature·cutoff 선택에 쓴다면 **held-out game을 먼저 고정하고 training game의 RQ2 결과만 사용**한다. RQ3의 reference trajectory, DTW 기준, imputation·scaling, feature selection, 모델·cutoff 선택은 training game의 내부 group split에서 다시 맞춘다. 전체 자료의 RQ2를 먼저 보고 후보를 바꿨다면 같은 held-out game은 독립 평가 자료가 아니다.

RQ3의 주 실험은 **회고적 pre-release 13-zone 예측**이다. 동일 cutoff·투구·game split에서 frequency/context baseline, static 한 frame, 순서 없는 여러 frame 요약, temporal summary, ordered sequence를 비교한다. Feature가 cutoff 이후 frame에 의존했는지 기록하고, 전체 영상으로 경계를 정한 결과는 online 성능으로 부르지 않는다. 주 지표 후보인 macro-F1 외에 zone별 support·recall, confusion matrix, log loss, game별 결과를 제시한다. 각 입력 수준의 **같은 평가 투구**에서 성능 차이와 game 단위 불확실성을 보고한다. 희소 zone이나 불균형 때문에 지표가 불안정하면 그 사실을 밝히고 안/밖 결과를 보조로 제시한다. 모델의 점수는 관측 zone label에 대한 예측 성능이지 실제 위치 오차나 목표 지점에 대한 command accuracy가 아니다.

### 6. 다른 game과 투수로 적용 범위를 넓힐 때

현재 연구의 직접적인 일반화 검사는 **한 투수의 새로운 game**이다. Held-out game의 camera view·zone 분포·QC 수준이 학습 game과 얼마나 다른지 함께 보고한다. 특정 view나 품질 수준의 표본이 부족하면 그 조건에 대한 결과는 제시하지 않거나 탐색적으로 표시한다. 단일 투수·FF 결과를 모든 투수나 구종으로 일반화하지 않는다.

다른 투수의 자료가 확보되면 동일 FF·zone 정의·QC 기준을 먼저 확인하고, 투수별 동작·camera·label 분포를 비교한다. 그 뒤 pitcher-specific/pooled 모델과 **투수 전체를 평가에서 제외한 unseen-pitcher 설정**을 별도 실험으로 평가한다. 같은 투수의 새로운 game에 대한 성능과 새로운 투수에 대한 성능은 다른 질문이다. 새 투수의 평가 투구를 reference·정규화 통계·모델 적합에 넣지 않는다. 현재 자료만으로 이 검사를 수행했다고 보고하지 않는다.

## 담당자가 남길 증거와 결정 기준

| 담당 단계 | 다음 단계가 받아야 할 기록 | 결론을 줄여야 하는 경우 |
| --- | --- | --- |
| **준호: Stage 0·1** | Pitch/video/game·zone join audit, 원본–정제–DTW 연결 검사, joint/phase별 QC와 제외 수, camera/affine pilot, 사용한 데이터·코드 버전 | 원본 추적 실패, camera 보정이 투구 차이를 제거, 특정 관절·구간의 낮은 coverage |
| **지혜: RQ1·RQ2** | Game 동일 비중 주 결과와 투구 수 가중 sensitivity analysis, QC/view/정렬 대안별 변동·effect, game별 표본·zone support | 분산 증가가 결측·정렬·view에만 의존하거나 RQ2 효과 방향이 품질 조건마다 바뀜 |
| **창민: RQ3** | 고정 split과 교집합 검사, training-only fit/selection 기록, 같은 cutoff·투구의 S/U/T/Q 비교, class·game별 성능과 불확실성 | Held-out game을 선택에 사용, class support 부족, temporal 개선이 일부 game/저품질 표본에서만 나타남 |

실제 표본이 오면 담당자는 **비교할 후보·QC pilot의 표본 추출 규칙·판단 기준을 RQ2의 zone 관계나 RQ3의 held-out 성능을 보기 전에 기록**한다. 숫자 QC threshold가 필요하면 pilot의 측정 품질 분포와 제외되는 pitch/game/zone 수를 근거로 정하되, RQ3에 영향을 주는 선택에는 held-out game의 관계·성능을 사용하지 않는다. 선택을 바꾸면 이전 결과에 미친 영향도 기록한다. 상세 결정 형식은 [AI handoff의 결정 기록 양식](AI_HANDOFF_project_design.md#설계-결정-기록-양식)을 따른다. 이 문서에 적힌 점검은 모두 **계획**이며, 결과 표나 그림이 만들어져 확인되기 전에는 완료로 표시하지 않는다.

발표에서의 핵심 설명은 다음과 같다.

> GT가 없는 중계 영상에서 2D keypoint의 절대 위치 오차를 측정했다고 주장하지 않는다. 대신 camera·occlusion·추적 품질을 정량적으로 점검하고 소규모 overlay로 명백한 실패를 확인한다. QC·보정·정렬 방식을 바꿔도 주요 결과가 유지되는지 검토한다. Zone은 원 출처와 투구의 연결·번호 변환을 확인하고, 예측 성능은 겹치지 않는 game의 관측 13-zone에서 평가한다. 다른 투수에 대한 일반화는 추가 자료를 확보한 뒤 별도로 검증한다.
