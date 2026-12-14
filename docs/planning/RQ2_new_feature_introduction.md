# RQ2 추가 feature 도입 검토

> **작성일: 2026-11-10 · 상태: 분석 제안.** 이 문서는 Gerrit Cole 포심의 2D pose에서 새로 계산할 feature와 RQ2에서 확인할 관계를 정리한다. Feature를 계산하거나 검정한 결과는 아니다. 기존 RQ2의 실제 코드·결과 파일은 이번 문서 작성 과정에서 확인하지 않았으므로, 아래의 ‘기존 분석’ 범위는 [후속 계획에 기록된 담당자 보고](RQ2_additional_research_plan.md#2-현재-결과와-해석-범위)를 따른다.
>
> 계산의 공통 원칙은 [feature 후보 정의](AI_HANDOFF_project_design.md#4-candidate-registry-계산할-feature의-범위), 품질·평가 독립성은 [측정 품질·평가 계획](measurement_quality_and_evaluation_plan.md)을 따른다. 이 문서의 후보는 해당 registry의 G03–G06과 T01–T03을 **RQ2에서 검사할 시점과 질문에 맞게 좁힌 것**이며, 이미 구현·검증됐다는 뜻은 아니다.

**요약:** 먼저 `FS` 순간의 몸통·손목 배치와 `PKH→FS`의 골반 이동을 계산한다. 앞발목 배치와 `FS` 이후 변화는 관절·event 품질이 허용할 때 확인한다. 모든 후보는 기존 RQ2와 **같은 투구·game에서 비교**하며, 새 feature가 유의해야 다음 연구로 넘어가는 것은 아니다.

## 1. 왜 이 후보를 살펴보나

보고된 RQ2의 주 동작 비교는 `PKH→FS`의 왼무릎·팔꿈치 각도와 손목–골반 거리에 집중했고, 검사한 정의에서는 같은 zone 투구가 더 비슷하다는 뚜렷한 근거를 얻지 못했다. 이 결과는 **`FS` 순간 몸통·팔의 배치, 좌우·상하 방향이 있는 이동, `FS` 이후의 변화량**까지 검사했다는 뜻은 아니다. 기존 거리 값은 방향이 다른 두 자세를 같은 크기로 나타낼 수도 있다. 현재 timing의 작은 탐색적 신호 역시 새로운 geometry feature의 유용성을 입증하지는 않는다.

다음 연구는 feature를 기계적으로 늘리기보다, motion capture 연구에서 반복해 다룬 **event 자세와 구간 변화**를 현재 영상에서 관측 가능한 2D 값으로 제한해 시험한다. 논문의 실험실 3D 변수, 실제 경기의 다중 카메라 3D 변수, 이 프로젝트의 단일 영상 2D proxy는 서로 다른 측정값이다.

| 근거 연구 | 원 연구의 목표와 관찰 | 이 문서에 반영한 범위 |
| --- | --- | --- |
| [Glanzer et al., 2021](https://pubmed.ncbi.nlm.nih.gov/31449438/) | 47명 투수의 3D kinematics에서 `foot contact (FC)`의 upper trunk tilt·shoulder abduction·shoulder horizontal abduction 등의 **투수별 투구 간 변동성**이 위치 일관성을 설명하는 모델에 포함됐다. | `FS`의 몸통과 팔 배치를 우선 후보로 둔다. 투수 간 일관성 결과를 Cole의 투구별 zone 연관성으로 옮기지 않는다. |
| [Manzi et al., 2021](https://scholars.direct/Articles/sports-medicine/aspm-5-040.php?jid=sports-medicine) | 프로 투수의 실험실 3D 분석에서 `FC`의 trunk tilt·lead hip flexion·shoulder abduction, `ball release (BR)`의 몸통 자세 등이 위치 지표의 중요 변수였다. 모든 투수는 zone 중앙을 겨냥했다. | 몸통·하체를 팔과 함께 검토한다. 실제 경기의 의도한 목표가 알려지지 않은 13-zone 결과와 논문의 중앙 목표 오차를 동일한 outcome으로 취급하지 않는다. 본문에서 kinematics를 투수별로 평균했다고 설명하므로 투구별 예측 근거로도 직접 사용하지 않는다. |
| [Manzi et al., 2024](https://jortho.org/pitch-classifier-model-for-professional-pitchers-utilizing-3d-motion-capture-and-machine-learning-algorithms/) | 3D kinematics로 strike/ball을 분류할 때 trunk flexion excursion, `FC`의 pelvis obliquity, hand separation의 trunk rotation이 상위 변수였다. 원 자료는 strike가 69.5%였고 모델 accuracy는 70.0%, AUC는 0.67이었다. | 한 event 값뿐 아니라 변화량도 시험한다. 이 결과를 우리 13-zone의 예측 성능 기대치로 쓰지 않는다. |
| [Lozowski et al., 2025](https://www.thieme-connect.de/products/ejournals/pdf/10.1055/a-2468-5645.pdf) | NCAA 경기 포심 699개에서 다중 카메라 3D kinematics와 공 tracking을 분석했다. `FC`의 trunk flexion·좌우 center of mass 이동, `BR`의 lateral trunk flexion과 pelvis rotation 등이 plate location과 관련됐다. | `FS` 자세와 골반 중심의 **부호 있는 이동**을 우선 시험하고, 품질이 허용하면 후기 몸통 변화를 살핀다. 골반 중심은 center of mass가 아니다. 논문의 높은 설명력에는 공의 release angle과 투수 효과가 포함돼 있어 pose만의 예측 성능으로 해석하지 않는다. 관찰 연구의 path 분석은 인과관계의 증거가 아니다. |
| [Escamilla et al., 2017](https://pubmed.ncbi.nlm.nih.gov/28968139/) | 18명 프로 투수의 motion capture에서 strike/ball 간 kinematic·kinetic·temporal parameter 차이를 발견하지 못했다. | 정밀 측정에서도 위치 신호가 항상 검출되는 것은 아니다. 새 feature에서도 null 결과를 허용한다. |
| [Kusafuka et al., 2020](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.00036/full), [Nasu & Kashino, 2021](https://www.tandfonline.com/doi/abs/10.1080/02640414.2020.1868679) | 공 tracking으로 측정한 release 위치·속도·투사각·spin과 최종 위치를 분석했고, 투사각의 중요성을 보고했다. **몸의 2D pose를 입력한 연구는 아니다.** | 후기 손·몸통 동작을 살펴볼 간접적인 기전 근거다. 손목 keypoint의 위치·방향을 실제 공의 release point나 투사각으로 부르지 않는다. |

**이번 후보에서 제외한 항목:** `PKH→FS` pose의 Fourier 성분은 위 위치 연구에서 직접 검증된 feature가 아니다. 이 프로젝트의 시계열은 [전처리 과정](../preprocess/README.md#6-단계별-처리와-해석)에서 약 30 fps로 줄이고 보간·평활화한다. 짧은 단발 동작의 Fourier 성분은 구간 길이와 처리 방식의 영향을 크게 받을 수 있어, 현재 RQ2에서는 event 자세와 방향이 있는 이동을 먼저 검토한다. 이는 Fourier 분석이 원칙적으로 불가능하다는 결론이 아니라 이번 분석의 우선순위 결정이다.

## 2. 계산할 feature

`p_j(t)`는 투구별 고정 몸통 길이로 정규화한 2D 좌표 `A`에서 frame `t`의 관절 `j` 위치다. `S(t) = (p_LS(t)+p_RS(t))/2`는 어깨 중심, `H(t) = (p_LH(t)+p_RH(t))/2`는 골반 중심이다. `T(t) = S(t)-H(t)`를 몸통 벡터로 둔다. `W(t) = p_RW(t)-p_RS(t)`는 Cole의 오른손 투구에서 throwing wrist의 어깨 대비 위치다. `FS`는 기존 전처리의 앞발 착지 **추정** 시점이며, 논문의 실제 발 접촉 측정과 동일하지 않다.

| 우선 | Feature와 계산식 | RQ2에서 확인할 질문 | 계산·해석 조건 |
| --- | --- | --- | --- |
| 1 | **`fs_projected_trunk_lean`** = `atan2(T_x(FS), T_y(FS))`. 영상의 위쪽을 `+y`로 둔 수직축 대비 **부호 있는 2D 방향**이다. | `FS` 몸통 방향이 같은 13-zone 투구 사이에서 더 비슷한가? 안쪽 9개 zone에서 좌우·상하 범주에 따른 방향성 경향이 있는가? | 몸통 벡터가 너무 짧거나 필요한 관절이 불확실한 frame은 제외·표시한다. 카메라 방향이나 affine 반전이 바뀌면 부호를 바로 비교하지 않는다. 3D trunk flexion·lateral flexion의 측정값이 아니다. |
| 1 | **`fs_wrist_relative_x/y`** = `W_x(FS), W_y(FS)`. 필요하면 기존 팔꿈치 각도의 **`FS` event 값**을 비교 기준으로 함께 기록한다. | 기존 손목–골반 *거리*에 없던 좌우·상하 손목 배치가 zone과 관련되는가? 거리 값이 비슷한 투구에서도 signed component가 다른가? | 오른손목·어깨의 유효성, 가림·보간 여부를 확인한다. `W`는 손목 pose이며 공의 release 위치나 ball flight angle이 아니다. |
| 2 | **`pkh_fs_hip_center_dx/dy`** = `H(FS)-H(PKH)`의 두 성분. `A`의 원점이 PKH 골반에 고정돼 있어도 구간 내 이동은 보존된다. | `PKH→FS`에서 골반 중심의 **이동 방향**이 zone과 관련되는가? 기존의 무릎 각도·event duration과 다른 정보를 주는가? | `PKH`·`FS` 시점과 골반 keypoint의 품질을 확인한다. 영상 평면의 이동이 실제 신체 center of mass 이동이나 마운드의 좌우 이동을 뜻하지 않는다. |
| 2 | **`fs_lead_ankle_relative_x/y`** = `p_LA(FS)-H(FS)`의 두 성분. | `FS`에서 앞발목의 상대 배치가 같은 zone 투구 간 더 비슷한가? 골반 중심 이동과 함께 보았을 때 관계가 달라지는가? | Cole의 lead leg가 왼쪽이라는 메타정보와 추출 관절 순서를 먼저 확인한다. 발목 위치는 실제 발의 지면 접촉점·3D stride length·foot rotation이 아니다. 발목을 이용한 `FS` 검출 오류가 이 feature에도 반영될 수 있다. |
| 조건부 | **`fs_late_trunk_delta`** = `lean(B)-lean(FS)`와 **`fs_late_wrist_dx/dy`** = `W(B)-W(FS)`. `B`는 pilot에서 품질이 확인된 후기 cutoff로 정한다. | `FS` 자세만 볼 때와 비교해 후기 변화의 크기·방향이 zone과 관련되는가? 기존 `PKH→FS` null 결과가 검사하지 않은 구간에 관계가 있는가? | `BR*`는 손목 속도 기반 proxy이며 실제 ball release의 GT가 아니다. `B`의 정의·유효 frame 수·가림·event 오차를 먼저 확인한다. `B`가 실제 release 이전임을 확인하지 못하면 ‘pre-release feature’로 부르지 않는다. 품질이 부족하면 분석을 보류한다. |

위의 **우선 1·2는 새로운 변수를 무조건 채택한다는 뜻이 아니라 계산과 품질 점검 순서**다. `FS`의 기존 팔꿈치 각도, 원본 timestamp의 `PKH→FS` duration, 기존 세 geometry feature는 새 효과를 비교하는 기준으로 유지한다. 각 후보의 `feature name`, 좌표계, 사용 관절, event 정의, 단위, 결측·보간 규칙, 계산 가능한 투구·game 수를 결과와 함께 기록한다.


## 3. RQ2에서 확인할 관계와 비교 방법

1. **먼저 측정 가능한지 확인한다.** Game/view가 다른 사례를 포함해 원본 frame과 overlay에서 `PKH`·`FS` 경계, 어깨·골반·손목·발목 추적, 보간과 관절 교체를 점검한다. `FS` 근처의 급변이 실제 동작인지 정렬·구간 접합의 영향인지 확인한다. 같은 투구에서 `A`와 가능한 `A_uncal`, event alignment와 DBA를 비교한다. Overlay와 자동 QC는 실패를 찾는 절차이지 keypoint의 절대 정확도 검증이 아니다.
2. **주 질문은 관측된 13-zone을 범주로 유지한다.** 동일한 유효 투구·game에서 기존 feature group과 새 `FS` 자세 group, `PKH→FS` 이동 group을 비교한다. 각 group의 feature를 미리 정한 방식으로 scaling해 투구쌍의 motion distance를 계산하고, `다른 zone 쌍의 평균 거리 − 같은 zone 쌍의 평균 거리`를 game별로 구한다. 값이 양수여도 효과크기·game별 방향·불확실성을 함께 보며, 단일 유의성만으로 채택하지 않는다. **서로 다른 유효 투구 집합에서 나온 수치 차이를 feature의 추가 효과로 해석하지 않는다.**
3. **방향성은 별도로 본다.** 카메라/view와 좌표계의 좌우 부호가 비교 가능하다고 확인된 뒤, 안쪽 9개 zone의 좌우·상하 세 범주와 trunk·손목·골반·앞발목의 signed component 관계를 사전 지정한 소수의 대조로 살핀다. 안쪽 zone의 명목상 중앙점은 실제 `plate_x/plate_z`가 아니다. 바깥 4개 zone에는 임의의 중앙점을 부여하지 않는다. `stand`, count, game, view에 따른 분포 차이를 확인한다.
4. **후기 group은 품질이 허용될 때만 분석한다.** `B`를 정한 이유와 `FS→B`의 frame 수·time span을 보고, `FS` 자세만 사용한 경우와 후기 변화량을 더한 경우를 동일 투구에서 비교한다. `B`를 바꾸거나 event 경계를 주변 frame으로 옮긴 sensitivity analysis도 결과를 보고 유리하게 선택하지 않도록 실행 전에 정한다.
5. **검정 단위를 지킨다.** 같은 투구가 여러 쌍에 반복되므로 투구쌍을 독립 표본으로 취급하지 않는다. 비교 가능한 game에서 game별 효과를 같은 비중으로 요약하고 game 단위 confidence interval을 보고한다. Permutation을 쓴다면 game 안에서 **투구 단위** zone label을 교환하되 `stand`·count 등으로 교환 가능성이 깨지지 않는지 확인한다. 여러 feature·방향·구간을 탐색했다면 가족별 검정 수와 다중비교 처리를 명시한다.

**해석 기준:** 안정적인 관계가 관찰되면 “이 2D feature와 관측 zone 사이의 연관성”으로 기술한다. 관계가 없거나 불안정하면 사용한 관절·구간·품질·표본·정렬 정의에서의 null 또는 불확실한 결과로 남긴다. 의도한 목표 위치가 없으므로 어느 경우에도 command accuracy나 인과적 제구 메커니즘의 증거로 부르지 않는다. RQ2에서 유의한 feature를 확보하는 것은 RQ3 진행 조건이 아니다.

## 4. RQ3로 넘길 때

RQ2의 zone 결과를 RQ3의 feature·cutoff 선택에 사용한다면, **RQ2 label 탐색 전에 held-out game을 고정하고 training game의 RQ2 결과만** 선택 근거로 쓴다. Reference pose, scaling, 결측 처리와 선택도 학습 game 안에서 맞춘다. `FS` 이후 feature를 RQ3에 넣으려면 예측 cutoff 이전에 실제로 관측 가능한 frame만 사용해야 한다. 전체 영상으로 계산한 DTW path의 앞부분을 잘라 사용하지 않는다. 최종적으로 같은 평가 투구에서 context-only, 기존 pose group, 새 pose group을 비교해 RQ2의 연관성이 새로운 game의 예측 정보로 이어지는지 따로 확인한다.
