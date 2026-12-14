# 야구 투구 영상의 2D 자세 시계열 분석: 연구 계획 (RQ1–RQ3 개정본)

> **현재 설계 확인:** 이 문서는 초기 연구계획을 담고 있다. 이후 정한 작업 순서·정규화·feature 후보·DTW timing 활용은 [현재 설계 요약](project_design.md)과 [AI handoff](AI_HANDOFF_project_design.md)를 우선한다. 아래에는 현재 설계와 직접 충돌하던 내용을 갱신했으며, 아직 데이터로 검증하지 않은 계획은 그대로 계획으로 읽는다.

> **연구 주제:** *Temporal Analysis of Baseball Pitching Mechanics Using 2D Human Pose: Motion Consistency, Pitch Location Association, and Prediction*
>
> **핵심 질문:** 동일 투수가 동일 구종을 반복해서 던질 때 2D 관절 기하학의 **시간적 패턴은 얼마나 일관적이며(RQ1)**, 그 차이는 **최종 투구 위치와 연관되는가(RQ2)**? 나아가 **release 이전 pose가 투구 전 context에 더해 최종 위치 예측 정보를 주며, static 자세보다 시계열 입력이 더 도움이 되는가(RQ3)**?

## 한눈에 보는 설계

| 항목 | 현재 계획 |
| --- | --- |
| 데이터 | 우선 같은 투수의 포심(FF) 약 3,000개를 목표로 한다. 실제 유효 표본 수와 `zone` 등 location label의 연결 여부는 전달받을 자료에서 확인한다. |
| 관측 단위 | 한 번의 투구 = 하나의 다변량 **2D Pose Time Series** |
| 기본 분석 집단 | **동일 투수 × 동일 구종**의 여러 game. game 단위 camera affine의 효과를 검증하고, 선택된 방식이 `none`이면 camera 보정이 되었다고 해석하지 않는다. |
| 자세 추출 | 투수 검출·추적 → **사전학습 ViTPose** → 프레임별 `(x, y, confidence)` |
| 특징 | 정규화 keypoint 궤적과 2D geometry를 모두 생성한다. 선행연구 feature, 상대좌표, 구간 변화, 관절 간 협응, 실제/DTW 유래 timing을 후보로 등록하고 검증 후 선택한다. |
| 시간 처리 | 현재 파이프라인의 **DTW path와 원래 timestamp**를 함께 보존한다. 정렬된 자세와 실제 tempo를 분리해 분석하고, pre-release 모델용 정렬은 별도로 검토한다. |
| **RQ1** | 투구 동작의 **관절별·구간별 일관성**: 평균 궤적, 분산, RMSE, DTW, 실제 이벤트 간 시간 차이 |
| **RQ2** | 투구 동작의 **시간적 차이와 Pitch Location의 연관성**: 같은/다른 위치 그룹 비교, 효과크기·불확실성·검정 |
| **RQ3** | **Pitch Location 예측**: 메타데이터·정적 자세 대비 시계열 특징의 추가 예측력 평가 |
| 목표 라벨 | 관측된 **13-zone을 RQ3 주 target**, zone 안/밖을 보조 target으로 둔다. 실제 label 번호 체계·유효 class/game 수는 전달본에서 검증한다. |
| 핵심 제약 | 실제 입력 FPS·규격은 전달본에서 확인한다. 현재 전처리 코드는 입력 시계열을 약 30fps로 정제한다. 카메라 투영·가림·BR* 추정 오차가 있으며 **3D 관절 운동 또는 제구 정확도라고 주장하지 않는다.** |
| 주요 평가 원칙 | ViTPose 품질 파일럿 선행; **경기 단위 분할**; RQ2의 쌍별 의존성·다중검정 주의 |

**프로젝트의 중심은 Pose Estimation 모델 개발이 아니라, 관측된 2D 투구 동작을 시계열로 정량화하고 통계적으로 분석하는 것이다.** RQ1은 위치 라벨과 관계없이 독립적으로 성립하도록 설계하고, RQ2·RQ3은 순차적 확장으로 수행한다.

---

## 1. 연구 동기와 범위

### 1.1. 투구 동작을 시계열로 분석하는 이유

투구는 Wind-up, Stride, Arm Cocking, Arm Acceleration, Follow-through의 연속된 동작 단계로 이루어진다. 따라서 한 프레임의 정적 자세만으로는 관절의 **궤적, 구간별 변동성, 움직임의 순서, 이벤트 간 타이밍**을 충분히 표현할 수 없다.

- **Osawa et al. (2025):** 2D Keypoint에서 계산한 기하학적 특징으로 프레임의 투구 Phase를 분류하고 이벤트/Phase를 정의했다. 이는 **기하학적 표현과 구간 정의**의 근거이지, 시계열 모델의 우월성을 직접 입증한 결과는 아니다.
- **Dobos et al. (2025):** 투구 동작을 관절 각도 시계열로 표현하고 시간 정규화·투수별 Ensemble Averaging·전체 궤적/이벤트별 비교를 수행했다. 이는 **정렬 및 궤적 비교 방법론**의 근거다. 다만 원 논문의 목적은 3D Motion Capture 측정 시스템의 타당도 검증이다.
- **Fleisig et al. (2009):** 투구 동작의 반복 변동성이 스포츠 생체역학에서 의미 있는 연구 대상임을 뒷받침하는 **RQ1의 연구 동기**다. 관절 운동학적 변동성과 시간적 변동성을 구분하는 데도 참고한다.
- **Glanzer et al. / Manzi et al.:** 통제된 환경의 정밀한 운동학 측정에서 투구 자세의 변동성과 위치 관련 지표 간 관계를 연구했다. 이는 **RQ2·RQ3의 가설 설정 배경**이지, 중계 영상 2D Keypoint에서도 같은 관계가 검출된다는 보증은 아니다.

### 1.2. 연구가 말할 수 있는 것과 없는 것

- 연구 대상은 **화면에 투영된 2D 관절 좌표와 기하학적 특징**, 그리고 Picklebot에서 관측된 최종 **Pitch Zone**이다.
- 실제 어깨 외회전, 골반/몸통 3D 회전, Hip–Shoulder Separation을 2D로 정확하게 측정했다고 주장하지 않는다.
- `zone`은 공의 **홈플레이트 통과 위치 범주**로 취급한다. 공이 지면에 떨어진 좌표가 아니다.
- **공이 실제로 도달한 위치**와 **투수가 의도한 목표 위치**는 다르다. 목표 위치가 없으면 제구 정확도(Command Accuracy)나 오투 원인을 평가할 수 없다.
- 위치와 동작의 연관성을 관찰하더라도 **인과적 효과**로 해석하지 않는다. 투구 위치·구종·카운트·타자·경기 상황에 따른 선택이 섞일 수 있다.
- 기본 Picklebot 표본이 특정 판정 유형의 투구로 구성되어 있으므로 결과를 모든 MLB 투구로 일반화하지 않는다.

---

## 2. Research Questions: 분석 목적, 측정량, 결과물

### RQ1. 투구 동작은 얼마나 일정한 시간적 패턴을 가지는가?

> **동일 투수·동일 구종의 투구 시계열을 정렬했을 때, 어떤 관절 특징과 어떤 동작 구간에서 투구 간 변동성이 큰가? 공간적 궤적과 실제 동작 타이밍의 일관성은 서로 다른가?**

**분석:**

1. 투구별 관절 기하학 시계열을 공통 상대 시간축에 정렬한다.
2. 같은 game 안에서 평균 궤적 및 **시점별 분산/표준편차**를 계산하고, game마다 같은 비중을 주어 요약한 값을 주 결과로 삼는다.
3. 관절별·동작 구간별 변동성을 비교하고, 투구 수에 따라 가중한 요약도 sensitivity analysis로 제시한다.
4. 개별 투구와 대표 궤적의 **RMSE**, 투구 쌍의 **DTW Distance**를 보조 지표로 구한다.
5. 시간 정규화 이전의 **실제 동작 소요 시간/이벤트 간 시간**도 별도로 분석한다.

Game $g$에서 유효한 투구 $i$가 $n_g$개인 특징 $j$, 정렬된 시점 $\tau$에 대해:

$$
\bar X_{g,j}(\tau)=\frac{1}{n_g}\sum_{i=1}^{n_g}X_{g,i,j}(\tau),\qquad
V_{g,j}(\tau)=\frac{1}{n_g-1}\sum_{i=1}^{n_g}\left(X_{g,i,j}(\tau)-\bar X_{g,j}(\tau)\right)^2.
$$

각 시점에서 유효 투구가 2개 이상인 game의 $V_{g,j}(\tau)$를 같은 비중으로 평균한다. Game 간 평균 궤적 차이는 game 안 투구별 변동과 분리해 보고하며, 유효 game·투구 수를 시점마다 표시한다. SD는 분산 요약값의 제곱근으로 feature의 원래 단위를 함께 제시한다.

$$
D_{i,j}^{\mathrm{RMSE}}=\sqrt{\frac{1}{T}\sum_{t=1}^{T}\left(X_{i,j}(t)-\bar X_{-i,j}(t)\right)^2},
$$

여기서 $\bar X_{-i,j}$는 **투구 $i$를 제외한** 사전에 정한 비교 집단의 대표 궤적이다(Leave-one-out). 비교 집단이 같은 game인지 전체 코호트인지 명시한다. 이는 개별 투구의 이탈 정도가 기준 평균에 자기 자신을 포함해 과소 추정되는 일을 줄이기 위한 제안이다. RQ3 입력에 쓰는 대표 궤적은 평가 game을 제외한 training game에서 다시 계산한다.

**주요 결과물:** 관절별 Mean ± SD Curve, 시간-관절 Variability Heatmap, Phase별 변동성 비교표, 투구별 RMSE/DTW 분포, 이벤트 간 시간 간격 분포.

**해석:** 분산이 크다는 것만으로 '실제 투구폼이 불안정'하다고 결론 내리지 않는다. **관절 추정 오차·구도 변화·이벤트 정렬 오차**도 함께 점검한다. RQ1은 위치와 유의한 관계가 없어도 독립적인 분석 결과를 제공한다.

### RQ2. 투구 동작의 시간적 차이는 Pitch Location과 관련이 있는가?

> **같은 투수가 같은 구종을 던진 경우, 유사한 위치로 향한 투구들의 동작 시계열은 서로 다른 위치로 향한 투구들보다 더 유사한가? 관련이 있다면 어느 관절 및 시간 구간에서 그 관계가 두드러지는가?**

**우선 분석:**

- 동일 투수·구종·가능하면 동일 구도에서 두 투구 $i,k$의 **관절/구간별 Motion Distance**를 계산한다.
- `zone`을 범주형 라벨로 취급하여 **같은 위치 범주 투구 쌍**과 **다른 위치 범주 투구 쌍**의 거리 분포를 비교한다.
- 미리 정한 전체 동작 비교를 **1차 분석**으로 두고, 관절별·구간별 비교는 탐색적 분석으로 구분한다.

$$
D_{ik}^{(j,p)}=d_{\mathrm{motion}}\!\left(X_i^{(j,p)},X_k^{(j,p)}\right),
$$

$$
\Delta_g=E_g\left[D_{ik}\mid \mathrm{different\ zone}\right]-E_g\left[D_{ik}\mid \mathrm{same\ zone}\right],\qquad
\Delta=\frac{1}{G}\sum_{g=1}^{G}\Delta_g.
$$

$\Delta>0$이면 '같은 Zone에 들어간 투구 쌍의 관측된 궤적 거리가 더 작다'는 방향이지만, 그 자체로 통계적 유의성이나 인과관계를 뜻하지는 않는다. 여기서 $G$는 같은 game 안에서 두 종류의 투구 쌍을 모두 비교할 수 있는 game 수다. 투구 수 가중 결과는 sensitivity analysis로 확인한다. 같은 game 안에 비교할 zone이 충분하지 않다면 검정을 강행하지 않고 분석 가능 범위와 대안을 기록한다.

여기서 $d_{\mathrm{motion}}$은 정렬된 궤적의 거리나 품질을 확인한 DTW distance 등에서 **zone 결과를 보기 전에** 정할 비교 규칙이다. DTW 자체를 필수 주 거리로 고정하지 않으며, 관절·구간·timing의 측정 품질과 game 안 비교 가능성을 확인한다.

**통계 분석 주의:**

- 같은 투구가 여러 쌍에 반복되므로 **투구 쌍을 서로 독립인 관측치로 보고 단순 t-test를 수행하지 않는다.** 투구 단위 라벨 Permutation, 경기 단위 Bootstrap 등 의존성을 고려한 절차를 설계한다.
- 위치 클래스 불균형을 고려하고, 투수/구종/구도 같은 층 내에서 비교한다. Zone 조합별 거리가 같은 방식으로 표집되도록 설계한다.
- 관절 × Phase 다중비교에는 FDR 등의 보정을 고려한다. 효과크기와 신뢰구간을 함께 보고한다.
- **보조 접근:** 투구별 각도·시간적 요약 특징의 분포가 위치 범주별로 다른지 Permutation 기반 검정 또는 단순 회귀모델로 평가한다.

**주요 결과물:** Same/Other Zone Motion Distance 비교, 관절·구간별 효과크기 Heatmap, 신뢰구간/검정 결과, 연관성 미검출 시 측정 정밀도와 표본 크기에 대한 해석.

**중요:** Picklebot의 Zone 숫자 차이를 유클리드 거리처럼 사용하지 않는다. 투구별 실제 `plate_x`, `plate_z`가 없는 현재 자료로는 연속적인 실제 위치 거리 분석을 수행하지 않는다.

**2026-11-05 설계 갱신:** 팀이 전달한 실제 추출본 필드 목록에는 `zone_source_raw`가 있고 투구별 실제 `plate_x`, `plate_z`는 없는 것으로 파악했다. 따라서 현재 RQ2는 원본 13-zone 범주를 기본으로 한다. Zone 번호 차이는 공간 거리가 아니므로, 안쪽 9개 zone에는 strike zone을 `[-1,1] × [-1,1]`로 정규화했을 때의 대표 중앙점 좌표를 붙여 좌우·상하 경향을 보조 분석한다. 바깥쪽 4개 zone은 방향·`outside` 여부로 표시하며 임의의 물리적 중앙점을 만들지 않는다. 대표 중앙점은 실제 공의 통과 좌표가 아니다. 구체적인 비교·검정과 해석 범위는 [설계 설명](project_design_detailed.md)과 [AI handoff](AI_HANDOFF_project_design.md)의 RQ2 절을 따른다.

### RQ3. 투구 동작의 시계열적 특징을 이용하여 공의 최종 위치를 예측할 수 있는가?

> **새로운 투구의 2D 자세 특징으로 Pitch Zone을 예측할 수 있는가? 특히 정적 자세만 사용했을 때보다 시간적 특징을 추가하면 실제로 성능이 개선되는가?**

**2026-11-06 설계 갱신:** 현재 주 target은 관측된 **13-zone 범주**, 보조 target은 같은 label의 **zone 안/밖**이다. 우선 한 투수의 FF에서 **회고적 pre-release 분석**을 수행하고, 성공과 데이터 품질을 확인한 뒤 online 예측을 별도 확장으로 검토한다. 다른 투수 자료가 확보되면 투수 간 동작 차이와 pitcher-specific/pooled 모델, 처음 보는 투수에 대한 일반화를 후속 질문으로 다룬다. 세부 선택 절차는 [설계 설명](project_design_detailed.md)과 [AI handoff](AI_HANDOFF_project_design.md)의 RQ3 절을 따른다.

**비교 조건(핵심 Ablation):** 같은 cutoff·평가 투구·game 분할에서 단계적으로 비교한다.

| 모델/입력 | 역할 |
| --- | --- |
| 학습 game의 zone 빈도 / 투구 전 context | 자세 없이 얻는 기준 성능. 현재 한 투수 실험에는 투수 ID 자체가 예측 정보가 아님 |
| **Static snapshot** | cutoff 시점의 좌표·2D geometry 한 장면 |
| **순서 없는 여러 frame 요약** | 평균·범위·SD 등으로 관측 frame 수의 효과를 확인 |
| **Temporal summary** | 변화량, 실제 event duration, prefix DTW timing의 추가 정보 |
| **Ordered sequence** | 시간 순서를 보존한 좌표·geometry 궤적의 추가 정보 |
| Context + pose 및 geometry·timing ablation | 상황 정보 대비 pose, 자세 대비 timing의 기여를 구분 |

**모델 후보:** 위치 빈도와 regularized multinomial logistic regression을 먼저 두고, 표 형태 feature에는 tree ensemble을 비교한다. 곡선을 낮은 차원으로 표현한 통계 모델은 선택 후보이며, ordered sequence에는 작은 TCN/GRU 계열부터 검토한다. Transformer는 유효 표본·game 수와 앞선 모델 결과가 뒷받침될 때 확장한다. ARIMAX는 현재의 투구별 13-zone 분류 후보에서 제외한다.

**평가:** 13-zone macro-F1을 주 지표 후보로 두고 실제 class/game 분포를 보고 확정한다. Zone별 support·recall, confusion matrix, log loss, 경기별 성능과 같은 투구에서의 static–temporal 성능 차이·불확실성을 보고한다. 모델·cutoff·전처리·feature selection·하이퍼파라미터 선택은 **Train/Validation 경기 내**에서만 수행한다.

**데이터 누출 방지:**

- Pre-release 예측을 목표로 한다면 입력을 **Ball Release 이전까지 관측 가능한 자세와 timing**으로 제한한다. 현재 `BR*`는 손목 속도 기반 proxy이므로 실제 release 경계와 오차를 확인하고 안전한 cutoff를 정한다. 전체 구간 DTW path를 단순히 잘라 쓰지 않고 예측 시점까지의 frame만으로 다시 계산한다.
- 회고적 pre-release가 주 실험이다. 전체 영상으로 경계를 확인했으면 그 사실을 명시하고 online 예측 성능으로 부르지 않는다. Online 확장에서는 이벤트·정규화·DTW·feature를 cutoff 이전 정보만으로 다시 계산해야 한다.
- 구속(`mph`), 회전수(`spin_rate`), 최종 공 위치 및 판정 결과는 **Pre-release Prediction 입력으로 사용하지 않는다.**
- 평균 궤적, 정규화 통계, 결측 처리 규칙, Feature Selection과 학습 파생 기준값은 학습 경기로만 산출한다.
- 같은 경기의 매우 유사한 프레임이나 투구가 Train과 Test에 나누어 들어가지 않도록 **경기 단위 분할**을 기본으로 한다.
- RQ2의 zone 관련 발견으로 RQ3 후보를 좁힐 계획이면 RQ2 탐색 전에 RQ3 평가 game을 분리하고 학습 game의 RQ2 결과만 사용한다. 전체 자료 RQ2 결과를 보고 바꾼 후보를 같은 평가 game에서 독립 검증한 것으로 보고하지 않는다.

**주요 결과물:** 모델 비교표, Static-only vs Temporal-added 성능 차이 및 신뢰구간, Zone 혼동 행렬, 주요 특징 Ablation/Permutation Importance.

**선택적 확장:** 관찰 가능 frame에 따른 성능 변화, online 예측, 여러 투수의 동작·모델 차이. 이전 문서의 '시간에 따른 예측 가능성'은 별도의 RQ가 아니라 **RQ3의 보조 실험**이다. 다중 투수에서는 game holdout과 unseen-pitcher 평가를 구별한다.

---

## 3. 데이터 점검 및 표본 구성

### 0단계. 메타데이터 기반 Feasibility Check

전처리 완료본을 전달받으면 먼저 manifest, 원본·압축 NPZ 구조, Picklebot 메타데이터와 location label 매칭을 집계한다. 현재 checkout에는 약 3,000개 완료본이 없어 수량과 연결 상태를 확인할 수 없다.

1. `pitcher × pitch × game_group_id × zone`별 투구 수, 중복·누락·라벨 분포 확인. 실제 추출본에 보고된 `game_pk`를 검증해 `game_group_id`의 기본값으로 삼는다. `pitch_uid`와 `video_asset_id`의 관계를 확인해 복수 영상을 독립 투구로 세지 않는다. `game_pk`가 없거나 충돌할 때만 `pitcher_mlbam_id + game_date`를 잠정 proxy로 검토한다.
2. 우선 같은 손 투구의 같은 구종(예: 우투수 포심 `FF`)을 선택하여 해석 범위를 줄인다.
3. **RQ1:** 특정 투수·구종에서 비교 가능한 반복 투구가 충분한가?
4. **RQ2:** 같은 그룹 안에서 위치 라벨이 최소 두 범주 이상 충분히 관측되는가?
5. **RQ3:** 여러 경기의 투구를 나눈 뒤에도 Train/Test 양쪽에 의미 있는 위치 분포가 남는가?

팀이 전달한 필드 목록에는 `zone_source_raw`가 있지만 실제 값·매칭 품질은 아직 확인되지 않았다. Picklebot `0~12`인지 원래 Savant `1~9, 11~14`인지 검증한 뒤 원본과 변환값을 모두 보존한다. 내부 9개·외부 4개의 13범주를 주 target으로 사용할 수 있는지 표본·game별 class 분포를 확인한다. 희소 class 때문에 평가가 불안정하면 이를 명시하고 사전 정의한 안/밖 보조 결과를 함께 보고한다. 13-zone 목표를 모델 성능을 본 뒤 유리하게 바꾸지 않는다.

현재 우선순위는 **같은 투수의 포심(FF) 약 3,000개 목표**다. 실제 표본 수는 전달받은 전처리 자료의 manifest, 품질 기준, game과 location label 매칭 결과로 확정한다. 여러 투수로의 확장은 현재 필수 범위가 아니다.

**산출물:** 투수·구종·경기 수, Zone 분포, 선택·제외 기준과 샘플 수를 기록한 Data Audit Table.

### 1단계. 여러 game과 품질 수준을 포함한 Pilot 및 수동 검증

같은 투수의 여러 game·카메라 구도·위치 라벨·품질 수준에서 표본을 뽑아 점검한다. 구체적인 pilot 수량은 실제 자료를 확인한 뒤 정한다. 비디오에 Keypoint를 Overlay하여 다음을 확인한다.

- 투수 검출과 추적 안정성(다른 선수 혼동, 카메라 전환, 불완전한 투구 구간).
- 어깨·팔꿈치·손목·골반·무릎·발목 관절의 누락/Confidence/불연속 점프.
- 동작 시작, Peak Knee Height(PKH), 앞발 착지(FS), 실제 Ball Release 중 **실제로 일관되게 표기 가능한 이벤트**. 현재 자동 검출 `BR*`가 손목 속도 기반 release proxy라는 점과 실제 release와의 오차를 확인한다.
- 비디오에 투수의 움직임이 충분히 관측되는지; 특히 손목 및 고속 동작 구간에서 현재 자료의 FPS와 해상도로 추정이 가능한지.
- 대표 프레임 일부에 수동 Keypoint를 표시하여 추정 오차를 대략 점검. 반복 실행 결과가 동일한 것만으로 정확도를 입증했다고 주장하지 않는다.

원본 17관절 좌표·confidence·timestamp·frame index와 전처리 후 시계열을 `video_id`로 연결해 보존한다. 현재 압축 완료본만으로 원본 full-FPS 시계열을 복원할 수 없으므로 전처리 코드 보완이 필요하다. 저신뢰도 관절은 일괄적으로 `0`을 대입하지 않고 Mask/Confidence를 보존한다. **짧은 결측만 보간**하고 큰 누락은 제외한다. Smoothing에 따른 분산과 DTW 변화는 민감도 분석한다. 다른 연구의 필터 설정을 현재 자료의 FPS 확인 없이 그대로 적용하지 않는다.

**Go/No-go:** 다수의 영상에서 동일한 규칙으로 추출·시간 정렬이 가능하고, 관찰된 투구 간 차이가 오검출과 구도 편차에만 지배되지 않는지 확인한다. 어려우면 관절/구간·투수/구종 수를 줄인다.

### 2단계. 카메라 구도 통제

중계 영상에서 **같은 투수의 같은 구종**이라도 2D 투영이 같다고 가정해서는 안 된다.

- 파일럿의 투구 **준비 자세 프레임**에서 투수 Bounding Box 위치·크기, 포수/홈플레이트 상대 배치, 보이는 마운드 구조를 검토한다.
- 영상의 유니폼·조명 유사성이나 실제 투구 동작 자체를 카메라 각도의 대리 변수로 오인하지 않는다.
- game 단위 affine 보정 좌표를 game 간 RQ1 비교의 주 후보로 사용하고, 보정 전 좌표와 game 안 분석을 대조한다. 보정으로 game 안 투구 차이가 지나치게 줄지 않는지 확인한다.
- stance만 사용하는 보정과 동작 시점까지 사용하는 보정을 구분한다. 동작 시점을 보정 기준에 넣으면 실제 game 간 동작 차이가 제거될 수 있다.
- 시각적으로 구분되는 camera/view group은 보정 효과를 확인하는 보조 정보로 활용한다. 동일 game이라는 이유만으로 동일 시점이라고 가정하지 않는다.

### 3단계. 2D 좌표 정규화 및 기하학적 특징 추출

각 투구 $i$의 프레임 $t$에서 관절 $j$의 2D 위치를 $p_{i,j,t}=(x,y)$라 한다. 현재 구현은 투구별 PKH 시점 골반 중심을 **모든 프레임에 동일한 원점**으로 적용하고, 준비 자세 몸통 길이에서 얻은 **투구별 고정 scale**을 사용한다.

$$
c_i=\frac{p_{i,LHip,t_{PKH}}+p_{i,RHip,t_{PKH}}}{2},\qquad
\tilde p_{i,j,t}=\frac{p_{i,j,t}-c_i}{s_i}.
$$

여기서 $s_i$는 준비 자세 구간의 몸통 길이 대표값이다. 준비 자세가 유효하지 않을 때 현재 코드는 game median, PKH 부근 길이 순으로 대체하고 출처를 남긴다. 이후 game 단위 affine 후보를 적용한 좌표 `A`와 적용 전 `A_uncal`을 구분한다. 선택된 방법이 `none`이면 두 좌표는 같으며 camera 보정이 적용되지 않은 것이다. 원점·scale만으로 3D camera 시점 차이가 제거되지는 않으며, affine도 정확한 3D 복원을 뜻하지 않는다. 매 frame 가변 scale은 현재 주 분석에서 채택하지 않았다.

| Feature Group | 구체적 특징 | 근거·주의 |
| --- | --- | --- |
| 2D Joint Angle | 좌우 팔꿈치·어깨·골반·무릎 관련 각도 | **Osawa** 정의 참고, 실제 3D 관절각 아님 |
| Relative Distance | 전완·상완·몸통·무릎 관련 정규화 거리 | Osawa의 `rt_trunk_dist` 기반 변수 참고 |
| Normalized Area | 팔꿈치/어깨/몸통/골반/무릎 관련 외적 크기 ÷ 기준 길이² | 이미지 평면의 면적 특징 |
| Ratio | `shoulder_hip_ratio` | 어깨 폭 / 골반 폭 |
| Joint/Bone | 정규화된 관절 상대좌표, 연결 관절 간 벡터 $p_b-p_a$ | 관절 간 상대 배치 표현; **ST-TR 모델 사용은 필수 아님** |
| Temporal | 관절 궤적 범위, 구간별 기울기, 시간적 변화량, 이벤트 간 간격 | 저FPS에서 순간속도·가속도 추정은 불안정할 수 있음 |

관절별 Confidence, 보간 프레임의 비율, 관측 가능 시점을 함께 저장한다. Osawa Table 1의 명시된 23개 항목과 추가 2D proxy를 후보로 넓게 계산하되, 품질·효과크기·game 간 재현성과 예측 기여를 평가해 선택한다. 기하학적 특징을 **원본 좌표보다 항상 더 정확한 측정값이라고 가정하지 않는다.** 상세 후보와 선택 방법은 [AI handoff](AI_HANDOFF_project_design.md)에 있다.

### 4단계. Temporal Alignment 및 Phase 처리

**Dobos의 방법:** 투구 시작을 Peak Knee Height로, 종료를 Ball Release + 시작~Release 시간의 10% 추가 구간으로 설정해 시간 정규화했다. 본 연구에서는 목적에 따라 **공통으로 관측 가능한 시작/종료 이벤트**를 사용하고, Pre-release 입력과 분리한다.

$$
\tau_i(t)=\frac{t-t_{s,i}}{t_{e,i}-t_{s,i}},\qquad \tau_i\in[0,1].
$$

- 현재 전처리 구현의 주 시간 정렬 결과는 **12관절 좌표에 대한 DTW path와 정렬된 좌표**다. 기준 투구의 각 frame이 대상 투구의 어느 원래 frame에 대응하는지 저장한다. Event/linear alignment는 비교 가능한 대안으로 검토하되 현재 구현 완료로 간주하지 않는다.
- **Osawa의 Phase**: Wind-up(시작~MLS), Stride(MLS~SFC), Arm Cocking(SFC~MER), Arm Acceleration(MER~BR), Follow-through(BR 이후).
- MER는 실제 **3D 어깨 외회전** 이벤트이므로 2D 영상에서 직접 정확히 검출한다고 가정하지 않는다. 현재 자동 이벤트는 onset, PKH, FS, BR*이며 BR*는 손목 속도에 기반한 release proxy다. 각 이벤트의 오차는 실제 자료에서 검증해야 한다.
- Phase별 분석은 **실제로 신뢰 가능한 경계만** 사용한다. Phase 자동 분류 모델 학습은 필수가 아니다. 이벤트가 불안정하면 '초반/중반/후반'처럼 더 거친 분석을 수행한다.
- 동작별 실제 duration과 timestamp를 별도로 보존한다. `timestamp[path[k]]`로 기준 동작 지점에 도달한 실제 시간의 time map을 만들고, event duration·warp profile을 timing 후보로 계산한다. DTW 기준 index 자체는 실제 시간 단위가 아니다.
- DTW path의 반복·건너뜀이나 `dtw_cost`는 먼저 정렬 품질 지표로 평가한다. time map의 예측 기여는 event duration만 사용한 모델과 비교해 확인한다.
- **RQ1:** 정렬된 pose와 정렬 전 실제 timing을 함께 분석한다. **RQ3:** pre-release 예측을 목표로 한다면 현재 전체 구간으로 계산한 path를 단순히 앞에서 자르지 않고, 예측 시점까지의 frame으로 별도 정렬한다. 이벤트와 affine 보정에도 미래 frame이 사용되는지 점검한다.

**산출물:** 각 투구의 `T × J × F` 특징 시계열, 시간 정렬 이벤트·실제 FPS·품질 Mask·위치 라벨·경기/구도 메타데이터.

---

## 4. RQ별 실험·평가 설계

| 구분 | 핵심 비교 | 통계/평가 | 우선순위 |
| --- | --- | --- | --- |
| RQ1 | 관절 × Phase/상대시간 변동성 | Mean/SD, 시점별 분산, RMSE, DTW, 실제 타이밍 차이 | **필수·주 분석** |
| RQ2 | 같은 Zone vs 다른 Zone 투구 간 동작 거리 | 효과크기, 투구 단위 Permutation, 경기 단위 불확실성, 다중검정 주의 | **필수·관계 분석** |
| RQ3 | 위치 빈도/context/Static/순서 없는 요약/Temporal summary/Ordered sequence | 13-zone macro-F1 주 지표 후보, zone별 support·recall, log loss, game별 평가, ablation | **한 투수 FF의 회고적 pre-release 주 실험** |
| 선택 확장 | 안쪽 zone의 명목상 중앙점·바깥쪽 방향/구도/관찰 시점 | zone 수준의 공간적 경향 비교 | 선택 |

### 평가 분할과 정보 누출 방지

- 실제 추출본에 보고된 **`game_pk`를 우선 검증해 사용**한다. 누락·충돌 사례에서만 `pitcher_mlbam_id + game_date`를 잠정 proxy로 검토하고 `group_source`와 근거를 남긴다. `pitch_uid`에 복수 영상이 있어도 Train/Test에는 같은 그룹으로 묶는다. 같은 game 안에 camera view 변화가 있으면 affine 적합 단위를 별도로 점검한다. 세부 비교·결정 절차는 [설계 설명](project_design_detailed.md)과 [AI handoff](AI_HANDOFF_project_design.md)를 따른다.
- 그룹 기준 Train/Test 분할 후 Train 안에서만 Scaling·Imputation·Feature Selection·전형 궤적 추정·모델 튜닝을 수행한다.
- 모델 비교는 동일한 Test 경기와 동일한 샘플 집합에서 한다.
- **RQ1 기술통계**는 연구 대상으로 정한 모든 사용 가능 투구를 요약할 수 있지만, **RQ3 예측용 대표 궤적**은 학습 데이터로만 계산한다.
- RQ2의 설명적 비교와 RQ3의 예측 성능은 다른 목적이다. **통계적으로 유의한 연관성과 높은 예측 정확도를 동의어로 해석하지 않는다.**

### 예상 가능한 결과와 대응

| 관측 결과 | 해석 및 후속 작업 |
| --- | --- |
| RQ1에서 안정적인 평균 궤적·구간별 변동성 관찰 | 관절·구간별 일관성의 특징을 정량적으로 제시 |
| RQ1 분산이 지나치게 큼 | 구도·Pose Confidence·프레임 경계·보간 오류부터 점검; 물리적 변동성으로 단정하지 않음 |
| RQ2에서 위치 연관성 검출 | 해당 관절/구간의 효과크기·신뢰구간과 다중검정 보정 결과 추가 보고 |
| RQ2에서 연관성 미검출 | '관계 없음'이 아니라 관측 정밀도·표본·검정력을 고려한 **미검출**로 해석 |
| RQ3에서 Temporal > Static | 시계열 특징의 추가 예측 정보를 지지하는 실험 결과 |
| RQ3에서 Temporal ≈ Static/Baseline | 중계 2D 데이터의 정보 제한 및 실험 설정에서의 예측 한계를 정량화; RQ1은 독립적 결과로 유지 |

---

## 5. 현실적인 실행 순서 및 체크포인트

| 단계 | 해야 할 일 | 완료 기준 |
| --- | --- | --- |
| **0. 데이터 계보** | 원본 17관절·confidence·timestamp·frame index와 정규화/DTW mapping 연결; 실제 표본·label audit | 정렬 전 시계열을 추적·복원할 수 있고 이용 가능한 투구 수를 확인 |
| **1. Feature engineering** | 2D 좌표·geometry·timing·협응 후보 registry, 계산과 품질 pilot | framewise/투구별 feature, mask, 후보별 계산법·품질 기록 |
| **평가 분할 관문** | RQ2의 zone label 탐색 전에 RQ3 평가용 game을 고정 | `game_pk` 기반 split manifest와 game별 13-zone support 기록 |
| **2. RQ1** | 정렬된 자세의 feature·시간대별 분산, game 안/간 차이, 실제 timing | RQ1 그래프·효과크기·측정 한계 |
| **3. RQ2** | location label과 동작 차이의 관계, 불확실성·다중비교 평가 | 관계 분석 결과 또는 미검출 한계 |
| **4. RQ3** | pre-release 입력 정의, 표현별 baseline/ablation, game 단위 평가 | 예측 비교표와 feature 기여·실패 분석 |

**우선순위:** 데이터 품질·시간 정렬 검증 → RQ1 완성 → RQ2 수행 → RQ3의 baseline·Static–Temporal 비교. RQ1은 location label 없이 먼저 진행할 수 있지만, RQ2의 label 기반 결과를 RQ3 설계에 활용하려면 위 평가 분할 관문을 RQ2 탐색 전에 통과해야 한다. 복잡한 모델 개발 때문에 RQ1을 희생하지 않는다.

### Go / No-Go 의사결정

| 점검 시점 | 계속 진행할 조건 | 조건 미충족 시 |
| --- | --- | --- |
| 메타데이터 집계 | 동일 투수·구종의 충분한 반복 투구 + 활용 가능한 Zone 분포 | 13-zone 분석 가능 범위와 불확실성을 보고하고, 안/밖 보조 분석의 가능성을 확인한다. 주 target 변경은 근거를 공유해 별도로 결정한다. |
| 파일럿 완료 | 선택한 관절에 일관된 2D 궤적을 얻고 동작 구간을 비교 가능 | 관절·구간 축소, 수동 기준 품질 점검 |
| 카메라 통제 | 주요 구도에 충분한 반복 사례 존재 | 주 분석을 구도/경기 제한 사례 연구로 축소 |
| RQ1 완료 | 변동성 분석이 측정 오류에만 지배되지 않음 | 품질 한계를 연구 결과로 명시; RQ2/RQ3 해석 축소 |
| RQ2/RQ3 | 검정 가능한 라벨 수·독립 평가 경기 존재 | 효과 추정의 불확실성과 데이터 한계 보고, RQ1 중심 최종화 |

---

## 6. 제안서용 짧은 요약

> 본 프로젝트는 야구 투구 중계 영상에서 ViTPose로 추출한 2D 관절 좌표를 다변량 시계열로 변환하여 투구 동작의 시간적 구조를 분석한다. 우선 동일 투수·포심 투구의 좌표를 game 간 카메라 차이까지 검토하며 정규화하고, DTW로 맞춘 자세 궤적과 정렬 전 실제 timing을 함께 분석해 **투구 동작의 일관성(RQ1)**을 정량화한다. 이어 관절 궤적 간 차이가 최종 투구 위치와 연관되는지 효과크기와 불확실성으로 평가하고(**RQ2**), 정적 자세만 사용하는 모델과 geometry·시계열·timing 특징을 추가한 모델의 예측 성능을 비교한다(**RQ3**). 본 연구는 고정밀 3D 운동역학을 복원하거나 제구 정확도의 원인을 밝히는 것이 아니라, **중계 영상의 2D 자세 시계열에서 어떤 동작 특성을 안정적으로 분석하고 최종 위치와 연결할 수 있는지** 검토하는 데 목적이 있다.

## 7. 선행연구와 역할

| 문헌 | 우리 연구에서의 역할 | 현재 독서 우선순위 |
| --- | --- | --- |
| [Osawa et al. (2025), *Automated Classification of Baseball Pitching Phases...*](https://doi.org/10.3390/app152212155) | 2D 기하학 특징(거리·각도·면적), Phase/Event 정의 | **핵심·검토 완료** |
| [Dobos et al. (2025), *Validation of pitchAI Markerless Motion Capture...*](https://doi.org/10.1080/14763141.2022.2137425) | 시간 정규화, Ensemble Averaging, 관절 시계열/이벤트별 분석, 측정 오차 | **핵심·검토 완료** |
| [Fleisig et al. (2009), *Variability in Baseball Pitching Biomechanics...*](https://doi.org/10.1080/14763140802629958) | 반복 투구의 일관성을 분석할 학술적 동기, 기하학적/시간적 변동성 | **RQ1 보강** |
| [Glanzer et al., *Relationship Between Variability... and Pitch Location*](https://doi.org/10.1080/14763141.2019.1642378) | 투구 동작 변동성과 Pitch Location Consistency의 선행 결과 | **RQ2 최우선** |
| [Manzi et al. (2021), *Kinematic Models for Pitch Location Metrics...*](https://scholars.direct/Articles/sports-medicine/aspm-5-040.php?jid=sports-medicine) | 위치 관련 운동학적 특징·회귀/변수 중요도 방법 | **RQ2/RQ3 보강** |
| [Kusafuka et al. (2020), *Influence of Release Parameters on Pitch Location...*](https://doi.org/10.3389/fspor.2020.00036) | 최종 위치에 영향을 주는 미관측 릴리스 상태의 물리적 중요성 | 필요시 |
| [Picklebot-130K 데이터 카드](https://huggingface.co/datasets/hbfreed/Picklebot-130K) / [ViTPose](https://arxiv.org/abs/2204.12484) | 데이터 제약과 2D Pose 추출 근거 | 구현 전 확인 |
| [Plizzari et al. (2021), ST-TR](https://doi.org/10.1016/j.cviu.2021.103219) | Joint/Bone 시계열 표현 및 Skeleton Transformer | **현재 핵심 선행연구에서 제외**, RQ3 확장 시 재검토 |

> **연구 설계상 최종 구분:** Osawa/Dobos의 **실제 수행 방법**과, 본 계획의 **RMSE를 통한 동일 투수 평균 궤적 이탈량·DTW의 위치 연관성 검정·Pitch Zone 예측 실험**은 구분한다. 후자는 기존 논문이 입증한 결과가 아니라 이번 프로젝트에서 새롭게 실행할 분석이다.
