# TS Related Work 분석 및 연구 아이디어 구체화

> **2026-11-05 업데이트:** 이 문서는 선행연구의 방법과 초기 연구 아이디어를 정리한다. 현재 프로젝트의 작업 순서, 정규화, feature selection, DTW timing 활용은 [현재 설계 요약](project_design.md)과 [AI handoff](AI_HANDOFF_project_design.md)를 따른다. 논문의 결과와 우리 데이터에 적용할 설계 제안을 구분해 읽는다.

---

## Automated Classification of Baseball Pitching Phases Using Machine Learning and Artificial Intelligence-Based Posture Estimation

#### 1. 이 논문이 해결하려는 문제

##### 임의의 투구 영상 프레임에서 추출한 2D Keypoint 정보를 이용해, 해당 프레임이 투구 동작의 어느 단계(Phase)에 속하는지 분류하는 모델을 개발하는 것

Overview

- Input: 단일 프레임에서 MediaPipe로 추출한 2D Keypoint

- Feature Engineering: 초록·본문에는 33개 feature로 기술되어 있지만, Table 1에서 이름과 정의를 확인할 수 있는 것은 23개다(거리 6, angle 8, ratio 1, area 8). 나머지 10개는 이 표만으로 재현할 수 없다.

- Model: Logistic Regression, Random Forest, LightGBM 비교

- Output: 해당 프레임을 5개 투구 단계 중 하나로 분류

투구 동작은 연속적으로 발생하지만 생체역학적으로는 서로 다른 단계로 구분 가능함. 논문에서는 다음 5개 Phase를 사용하여 투구 동작을 구분함.

| Phase            | 시작    | 종료    | 주요 특징           |
| ---------------- | ----- | ----- | --------------- |
| Wind-up          | 동작 시작 | MLS   | 앞다리 들어 올리기      |
| Stride           | MLS   | SFC   | 앞다리를 내디디며 착지    |
| Arm cocking      | SFC   | MER   | 어깨의 최대 외회전까지    |
| Arm acceleration | MER   | BR    | 공을 놓는 순간까지      |
| Follow-through   | BR    | 동작 종료 | 공을 놓은 이후 감속·마무리 |

\* MLS(Maximum Lift of Stride Leg), SFC(Stride Foot Contact), MER(Maximum External Rotation), BR(Ball Release)

#### 2.  핵심 방법론

##### 데이터 구성

| 항목             | 논문 설정                                        |
| -------------- | -------------------------------------------- |
| 참가자            | 일본 고등학교의 건강한 오른손 투수 500명                     |
| 영상             | 투수당 1개 투구 영상                                 |
| 카메라            | 정면 스마트폰 카메라                                  |
| 해상도·FPS        | 1080p, 240fps                                |
| Pose Estimator | MediaPipe                                    |
| 사용 관절          | 어깨·팔꿈치·손목·골반·무릎·발목, 좌우 총 12개                 |
| 예측 대상          | 각 프레임이 속한 5개 투구 Phase                        |
| 모델             | Logistic Regression, Random Forest, LightGBM |

##### Feature Engineering

원본 Keypoint는 단순히 \((x,y)\) 좌표지만, 이 좌표 자체는 신체 움직임을 해석하기 어려움

저자들은 33개의 feature를 사용했다고 서술하지만, Table 1에 이름이 명시된 기하학적 항목은 23개다. 아래 유형과 표는 **확인 가능한 23개 항목**을 설명한다. 우리 연구에서 이 feature를 도입할지는 계산 가능성과 측정 품질, RQ별 효용을 따로 검증한다.

**A. Joint Angle**

예를 들어 어깨 \(S\), 팔꿈치 \(E\), 손목 \(W\)가 있다면 팔꿈치 각도는 다음처럼 계산가능

$$
\theta_E=
\cos^{-1}\left(
\frac{(S-E)\cdot(W-E)}
{\|S-E\|\|W-E\|}
\right)

$$

이 값은 팔꿈치가 얼마나 굽혀져 있는지를 이미지 평면에서 표현함.

원본 좌표와 달리 이미지 안에서 사람이 평행이동하거나 일정하게 확대되는 변화에 상대적으로 강인하다는 장점이 있음.

**B. Relative Distance**

사람의 체격이나 이미지 크기가 달라도 상대적인 기하학적 크기를 비교가능하도록 정규화
하나의 예시로 팔꿈치와 손목 사이의 거리를 계산하고, 상체 길이로 정규화하는 방식이 여기에 해당함.

$$
d_{\text{forearm}}
=
\frac{\|W-E\|}{\|S-H\|}
$$

\* 여기서 \(H\)는 골반 Keypoint

**C. Geometric Area**

벡터의 외적을 이용하여 신체의 기하하적 영역을 계산함

예를 들어 어깨·팔꿈치·손목으로 형성된 기하학적 영역을 아래와 같이 계산 가능

$$
A=|(E-S)\times(W-E)|

$$

2D 벡터의 외적 크기는 평행사변형의 면적에 해당하므로 이를 몸통 길이의 제곱으로 나누어 정규화

이런 특징은 단순 거리뿐 아니라 팔이 이미지 평면에서 얼마나 펼쳐져 있는지를 반영함.

**전체 Parameter Table (논문 내 Table 1.)**

| Parameter               | Definition                                                                                                                                                                     |
| ----------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `norm_rt_forearm_dist`  | Distance between the right elbow and right wrist joints, normalized by `rt_trunk_dist`.                                                                                        |
| `norm_rt_uparm_dist`    | Distance between the right shoulder and right elbow joints, normalized by `rt_trunk_dist`.                                                                                     |
| `norm_rt_hip_dist`      | Distance between the right shoulder and right hip joints, normalized by `rt_trunk_dist`.                                                                                       |
| `norm_rt_knee_dist`     | Distance between the right hip and right knee joints, normalized by `rt_trunk_dist`.                                                                                           |
| `norm_lt_hip_dist`      | Distance between the left shoulder and left hip joints, normalized by `rt_trunk_dist`.                                                                                         |
| `norm_lt_knee_dist`     | Distance between the left hip and left knee joints, normalized by `rt_trunk_dist`.                                                                                             |
| `rt_elbow_angle`        | Angle formed by the right shoulder, right elbow, and right wrist joints.                                                                                                       |
| `rt_shoulder_angle`     | Angle formed by the right elbow, right shoulder, and right hip joints.                                                                                                         |
| `lt_elbow_angle`        | Angle formed by the left shoulder, left elbow, and left wrist joints.                                                                                                          |
| `lt_shoulder_angle`     | Angle formed by the left elbow, left shoulder, and left hip joints.                                                                                                            |
| `rt_hip_angle`          | Angle formed by the right shoulder, right hip, and right knee joints.                                                                                                          |
| `rt_knee_angle`         | Angle formed by the right hip, right knee, and right ankle joints.                                                                                                             |
| `lt_hip_angle`          | Angle formed by the left shoulder, left hip, and left knee joints.                                                                                                             |
| `lt_knee_angle`         | Angle formed by the left hip, left knee, and left ankle joints.                                                                                                                |
| `shoulder_hip_ratio`    | Ratio of the distance between the left and right shoulder joints to the distance between the left and right hip joints.                                                        |
| `norm_rt_elbow_size`    | Cross product of the vector from the right shoulder to the right elbow and the vector from the right elbow to the right wrist, normalized by the square of `rt_trunk_dist`.    |
| `norm_rt_shoulder_size` | Cross product of the vector from the right shoulder to the right wrist and the vector from the right shoulder to the right hip, normalized by the square of `rt_trunk_dist`.   |
| `norm_rt_trunk_size`    | Cross product of the vector from the right shoulder to the left shoulder and the vector from the right shoulder to the right hip, normalized by the square of `rt_trunk_dist`. |
| `norm_lt_trunk_size`    | Cross product of the vector from the right shoulder to the left shoulder and the vector from the right shoulder to the left hip, normalized by the square of `rt_trunk_dist`.  |
| `norm_rt_hip_size`      | Cross product of the vector from the right hip to the right knee and the vector from the right shoulder to the right hip, normalized by the square of `rt_trunk_dist`.         |
| `norm_rt_knee_size`     | Cross product of the vector from the right knee to the right ankle and the vector from the right hip to the right knee, normalized by the square of `rt_trunk_dist`.           |
| `norm_lt_hip_size`      | Cross product of the vector from the left hip to the left knee and the vector from the right shoulder to the left hip, normalized by the square of `rt_trunk_dist`.            |
| `norm_lt_knee_size`     | Cross product of the vector from the left knee to the left ankle and the vector from the left hip to the left knee, normalized by the square of `rt_trunk_dist`.               |

#### 3. 중요한 Insight

##### 투구 동작이 구분 가능한 시간적 단계들을 가진다

투구는 Wind-up → Stride → Arm Cocking → Arm Acceleration → Follow-through의 연속적인 과정이고, 각 단계는 구분되는 관절의 기하학적 특성을 가짐. 각 프레임의 2D 기하학적 특징만으로 투구 Phase를 높은 정확도로 분류 가능

=> 투구 동작 전체를 이해하기 위해서는 관절 위치의 시간적 변화를 분석할 가치가 있음 (시계열 데이터로 다루는 이유에 대한 정당화 가능)

##### 어느 관절이 Phase 분류에 유용했는가?

저자들은 각 프레임의 기하학적 특징을 LightGBM에 입력했고, 
전체 Classification Accuracy는 99.71% / Phase별 Recall에는 차이가 있었음.

| Phase                | LightGBM Recall |
| -------------------- | --------------- |
| Wind-up              | 99.78%          |
| Stride               | 99.55%          |
| **Arm cocking**      | **94.78%**      |
| **Arm acceleration** | **86.84%**      |
| Follow-through       | 98.13%          |

- 가장 눈에 띄는 점: 
  Arm cocking과 Arm acceleration 구분이 상대적으로 어렵다는 것
  => 공을 놓기 직전의 짧고 빠른 동작일수록 Phase의 경계를 구분하기 어려움

- Feature Importance 확인 결과: 
  정규화된 오른쪽 골반 관련 면적, 오른쪽 골반 각도, 몸통 면적, 오른쪽 무릎 각도 등이 투구 Phase를 구분하는 데 기여도가 큼 (하지만 우리의 연구 질문인 투구 위치 구분에는 다른 feature가 더 중요할 수 있음)

##### 우리의 연구에 어떻게 적용 할 것인가?

| 원 논문                         | 우리 프로젝트에서의 적용            |
| ---------------------------- | ------------------------ |
| MediaPipe 기반 Pose Extraction | ViTPose로 대체              |
| Joint Angle/Distance/Area    | 동일한 기하학적 특징 구성           |
| 프레임별 크기 정규화                  | 시간적 변화 보존을 고려해 정규화 방식 비교 |
| 5개 Pitching Phase            | RQ1의 구간별 변동성 분석에 활용      |
| LightGBM Phase Classifier    | 충분한 Phase 라벨이 있을 때만 도입   |
| SHAP Feature Importance      | RQ3 예측 결과 해석에 활용         |

1. **정규화 방식에 대한 고려:**
   원 논문은 매 프레임 몸통 크기를 다시 계산하여 거리와 면적을 정규화하지만, Discussion에서 이런 방식이 시간에 따른 몸통 크기의 변화를 분석하는 경우에는 부적절할 수 있으며, 첫 프레임 기준 정규화가 더 적합할 수 있다고 언급함 
   
   => 시계열 데이터로서 다루기엔 해당 정규화 방법은 다소 부적절 할 수 있음
   따라서 우리 연구에서는 고정된 초기 자세 또는 각 투구의 기준 프레임 (예를들면 투수가 서 있는 첫 프레임 등)을 이용한 정규화를 먼저 사용하고, 프레임별 정규화를 민감도 분석으로 비교하는 방법을 추천한다고 함.

2. **원 논문의 Classification Task:**
   원 논문은 Phase Classification이 목적이므로 프레임별 LightGBM을 사용했지만 우리는 투구의 연속적인 시계열 패턴이 관심 대상이기 때문에, 본 연구의 데이터 처리 방식과 모델 선택을 그대로 적용 할 이유는 전혀 없음.
   
   => Feature Engineering방식을 통해 어떤식으로 2D 관절 좌표로부터 유용한 투구 Pose 정보를 담는 feature를 생성하는지 / 투구 Phase를 어떻게 나누고 정의하는지 그 방법을 통해 우리가 수행한 Temporal alinging이 적절했는지 평가하고 수정하는데 이용

#### 4. 직접 읽어볼만한 부분

| 페이지    | 읽을 내용                   | 이유                           |
| ------ | ----------------------- | ---------------------------- |
| 3쪽     | Figure 1                | 투구 Phase와 이벤트 정의             |
| 5~6쪽   | Section 2.3, Table 1    | 기하학적 Feature Engineering의 핵심 |
| 7쪽     | Section 2.5             | MLS·SFC·MER·BR 정의            |
| 8~10쪽  | Table 2, Figures 6~7    | 분류 성능과 특징별 기여도               |
| 12~13쪽 | Discussion의 Limitations | 정규화·Depth·시간적 모델링의 한계        |

---

## Validation of pitchAI markless motion capture using marker-based 3D motion capture

#### 1. 이 논문이 해결하려는 문제

##### 스마트폰 영상 하나로 추정한 투구 동작이 실제 고정밀 3D Motion Capture로 측정한 동작과 얼마나 일치하는가?

**기존 연구의 한계점**

Common method for accurate caputre and assessment of 3D human movement 
->Marker based (모션 캡쳐 장치 이용)

- Require a lab environment and attatchment of markers or sensors to body

- technical knowledge, setup experiment, expensive equipment, time-entensive, cotrolled condition (비효율적)

- 실험장비 때문에 경기와 같은 Natural한 투구가 불가능함
  (-> 이러한 한계점들을 이용하여 우리 연구의 필요성이나 정당성을 확보 가능) 

**단일 카메라 기반의 `pitchAI`라는 시스템을 기존 Marker-based Motion Capture와 비교**

| Reference          | Estimated                 |
| ------------------ | ------------------------- |
| OptiTrack          | pitchAI                   |
| 11 Cameras · 240Hz | Single iPhone 11 · 240fps |
| 48 Body Markers    | 2D → learned 3D           |
| 정밀한 3D 관절 운동 측정    | 영상 기반 3D 관절 운동 추정         |

\*` pitchAI` 

단순한 2D Keypoint 시스템이 아님. 먼저 2D에서 19개 관절 중심을 추출한 뒤, Marker-based 데이터를 이용해 학습한 신경망으로 3D Landmark 위치를 추정하는 방식 -> 입력은 19개 관절의 2D 좌표 38차원, 신경망은 100개 Hidden Unit을 가진 단일 은닉층 구조를 사용하여 159차원의 3D 출력으로 변환
(우리 연구의 2D ViT Pose keypoints와 방법론적 차이 있을 수 있음)

#### 2. 핵심 방법론

##### Feature Engineering

**Joint angle / Spationtemporal Features 중 2D projection 가능한 것들 (논문 내 Table 1.)**

| 지표            | 의미                | 2D 프로젝트에서의 활용          |
| ------------- | ----------------- | ---------------------- |
| E.FLEX        | 투구 팔의 팔꿈치 굴곡      | 이미지 평면 각도로 계산 가능       |
| S.ABD         | 어깨 외전             | 2D 투영 각도로 근사 가능        |
| S.HABD        | 어깨 수평 외전          | 카메라 구도에 크게 의존          |
| **S.ROT**     | **어깨 외회전**        | **순수 2D에서는 직접 측정 어려움** |
| K.EXT         | 뒷다리 무릎 신전         | 2D 각도로 계산 가능           |
| K.EXT2        | 앞다리 무릎 신전         | 2D 각도로 계산 가능           |
| T.FWD         | 몸통 전방 기울기         | 관찰 방향에 따라 근사 가능        |
| **T.TW**      | **몸통 회전**         | **실제 3D 회전 측정 불가**     |
| **P.TW**      | **골반 회전**         | **실제 3D 회전 측정 불가**     |
| **H-S**       | **골반과 어깨의 회전 차이** | **실제 3D 회전 차이 측정 불가**  |
| Stride Length | 보폭                | 상대적인 2D 발목 거리로 근사 가능   |

본 연구에서 생체역학적으로 중요하게 사용하는 feature들이지만 3D/2D 차이로 인하여 일부 feature는 사용 불가능하고, 근사적으로 계산 가능한 feature들도 실제 3D 관절 각도라는 용어보다 **2D Projected Joint Angle**로서 근사적으로 계산되었음을 명시하고 사용해야함.

##### Temporal Normalization

- 투구 시작: 앞다리 무릎의 수직 좌표가 최대가 되는 순간(Peak Knee Height)

- 투구 종료: Ball Release 시점에서, 시작~Release 소요 시간의 10%만큼 더 지난 순간

- 정규화 이후: 같은 투수의 투구들을 평균(Ensemble Averaging) 
  -> 우리 연구에서는 평균을 구하고 각 투구 별로 분산까지 구하는 것이 좋음

=> 각 투구의 시간축을 정규화하고 같은 투수의 여러 투구를 평균 내어 정규화를 적용하여 모두 동일한 상대적 시간축 위로 정렬

예를 들어 다음처럼 표현 가능

$$
\tilde X_i(\tau),\qquad \tau\in[0,1]
$$

$\tau=0$은 최고 무릎 높이 시점, $\tau=1$은 정규화 구간의 종료 시점이야.

그러면 각 투구의 팔꿈치 각도 궤적을 평균해 대표 패턴을 만들 수 있어.

$$
\bar\theta_j(\tau)
=
\frac{1}{N}\sum_{i=1}^{N}\theta_{i,j}(\tau)
$$

여기서 $j$는 관절, $i$는 투구 번호야.

우리 RQ1에서는 여기에 한 단계 더 나아가 분산도 계산 가능함

$$
V_j(\tau)
=
\frac{1}{N-1}
\sum_{i=1}^{N}
\left(\theta_{i,j}(\tau)-\bar\theta_j(\tau)\right)^2
$$

논문의 **Temporal Normalization**과 **Ensemble Averaging** 방법을 차용하고, 투구 간 변동성 분석을 추가하는 방식 

##### 투구 폼 시계열 사이의  오차 비교법

저자들은 두 측정 시스템(Reference - Estimated)이 만들어낸 관절 각도 시계열을 비교할 때 $r^2$와 RMSE를 사용

$(RMSE=
\sqrt{
\frac{1}{T}\sum_{t=1}^{T}
(\theta_{\text{ref}}(t)-\theta_{\text{est}}(t))^2
})$

- $r^2$는 두 관측값 사이의 선형적 일치 경향을 보여주는 지표

- RMSE는 실제 각도 값의 차이가 어느 정도인지 보여주는 지표

+) Bland–Altman 분석 추가적으로 사용 => 평균적인 측정 편향(Bias)과 두 시스템 간 차이가 어느 범위에 분포하는지(Limits of Agreement)를 살펴보는 방식 -> 우리 연구와는 큰 연관 없음

#### 3. 중요한 Insight

##### 관절 각도를 전체 투구 과정에서 연속적으로 변화하는 시계열로 표현

관절 각도를 특정 시점에서만 측정하지 않고 전체 투구 과정에서 연속적으로 변화하는 시계열로 표현 -> 서로 다른 투구의 시간축을 정규화하고, 전체 궤적과 주요 이벤트의 관절 각도를 각각 비교
이를 통해 다음과 같은 주장 뒷받침 가능

- 투구 동작은 관절 각도의 시간적 궤적으로 표현할 수 있다.

- Temporal Normalization을 통해 서로 다른 투구의 운동학적 궤적을 공통 시간축에서 비교할 수 있다.

- 전체 시계열과 특정 이벤트의 관절 상태는 서로 보완적인 분석 대상이다.

=> 투구 자세의 관절 위치 정보를 시계열 데이터로서 분석해볼만한 가치에 대한 정당화 가능. 하지만 투구 동작은 얼마나 일정한 시간적 패턴을 가지는가? / 투구 간 동작 변동성이 실제로 분석할 만한 의미가 있는 특성인가? 이 두 가지 질문에 대한 답을 주지는 못함.

##### 전체 시계열 비교 (논문 내 Table 2.)

| 관절 특징        | $r^2$ | RMSE   |
| ------------ | ----- | ------ |
| 투구 팔 팔꿈치 굴곡  | 0.90  | 10.53° |
| 투구 팔 어깨 외전   | 0.92  | 7.29°  |
| 투구 팔 어깨 외회전  | 0.88  | 16.67° |
| 글러브 팔 어깨 외회전 | 0.69  | 20.78° |
| 몸통 전방 기울기    | 0.88  | 5.45°  |
| 몸통 측면 기울기    | 0.88  | 4.37°  |
| 몸통 회전        | 0.98  | 6.53°  |
| 골반 회전        | 0.98  | 6.51°  |
| 앞다리 무릎 신전    | 0.92  | 11.42° |

몸통과 골반의 회전 시계열은 상당히 높은 $r^2$를 보였지만, **일부 팔 관절의 추정 오차는 꽤나 크게 나타남**
=> 단일 카메라를 이용한 3D 추정에서도 모든 관절을 똑같이 신뢰할 수는 없음 (2D->3D 추정의 한계). 심지어 우리의 연구는 2D keypoints를 3D 추정 없이 사용하므로 Motion Capture 방식만큼 정확한 3D 생체 역학적 신호를 그대로 담기는 어려울 것으로 예상

**특히 주목해야 할 결과: 투구 후반으로 갈수록 측정이 어려워짐**

저자들은 주요 시점인 FP(앞발 착지), MER(어깨 최대 외회전), BR(공을 놓는 순간)에서 별도로 측정 정확도를 비교한 결과 관절 특징을 종합한 RMSE의 대표값이 대체로 증가하는 경향을 보임
=> 투구 동작 후반으로 갈수록 움직임이 빠르게 진행되고, 그만큼 중요한 이벤트 사이에 확보되는 프레임 수가 적어짐 + 투구 간 동작 변동성이 후반에 커질 수 있다는 선행연구 결과도 뒷받침 됨

##### 우리의 연구에 어떻게 적용할 것인가?

1. **Error = 동작의 변동성 + 측정의 변동성**
   우리 연구에서도 투구 동작의 후반부에 분산이 크게 나타날 수 있지만 이것이 실제 선수의 움직임 분산이 큰 것인지, ViT Pose estimation error가 큰 것인지 구분하는 분석이 필요함.

2. **Signal Processing: Filtering과 Missing Value Interpolation**
   본 논문에서는 Markerless 데이터에 대해 다음 전처리를 적용
   
   | 전처리                         | 논문의 방법                                 | 목적                 |
   | --------------------------- | -------------------------------------- | ------------------ |
   | Low-pass Filtering          | 4차 Zero-lag Butterworth, Cutoff 13.4Hz | 좌표 시계열의 고주파 노이즈 억제 |
   | Missing Value Interpolation | Akima Spline                           | 추정되지 않은 좌표 구간 보간   |
   | 2D-to-3D Correction         | 학습 기반 신경망                              | 3D 관절 위치 추정        |
   
        이 중 Interpolation 및 filtering 방법론 참고하거나, 우리의 전처리 방법론의 근거로서 사용 가능

3. **Event-based Analysis**
   전체 시계열이 비슷하더라도 특정한 중요한 시점의 자세는 다를 수 있기 때문에 서로 다른 granularity의 분석이 필요할 수 있음. (본 논문은 관절 움직임을 두 가지 관점에서 분석 )
   -> Full Time-series Analysis: 전체 관절 각도 궤적을 비교
   -> Discrete Event Analysis:  주요 이벤트인 다음 세 시점에서 별도로 관절 각도를 비교
   
   - FP: Foot Plant
   
   - MER: Maximum Shoulder External Rotation
   
   - BR: Ball Release
     (다만 2D 좌표로 MER 이벤트를 재현 X -> 이벤트를 새롭게 정의할 필요성이 있을 수 있음)

4. RMSE 기반으로 투구의 일관성을 정량화
   RMSE를 서로 다른 두 측정 시스템의 각도 시계열을 비교하는 데 사용 -> 개별 투구와 해당 투수의 대표 동작 패턴(예를 들면 평균?)을 비교하는 데 활용 가능
   => 이렇게 하면 다음 두 가지 결과를 구할 수 있음
   
   1. 관절별 평균적인 변동성: 어떤 관절의 궤적이 일관적인가?
   
   2. 투구별 패턴 차이: 어떤 투구가 평소의 동작에서 크게 벗어났는가?

#### 4. 직접 읽어볼만한 부분

| 페이지       | 읽을 내용                                        | 이유                   |
| --------- | -------------------------------------------- | -------------------- |
| 5~6쪽      | Marker-based/Markerless Processing, Figure 1 | 전처리 파이프라인            |
| 7~8쪽      | Table 1, Kinematic Analysis, Data Analysis   | 특징 정의와 시간 정렬         |
| 9~10쪽     | Table 2, Figure 2                            | 전체 관절 각도 시계열의 오차     |
| 11·13·15쪽 | Tables 3~5                                   | 주요 이벤트에서의 측정 정확도     |
| 16~18쪽    | Table 6, Discussion                          | 측정 한계, 카메라·가림·FPS 문제 |

---

## 두 논문을 종합해서 우리 프로젝트를 어떻게 설계할 것인가?

현재 합의한 작업 흐름은 [설계 요약](project_design.md)에 정리했다. 아래 RQ별 문단에는 초기 아이디어도 남아 있으므로 확정된 구현 지침으로 읽지 않는다.

### 1. RQ1: Motion Consistency

**우리가 분석할 것: 같은 투수의 여러 투구에서 각 관절의 시간적 패턴이 얼마나 일정한가?**

현재 프로젝트에서는 Osawa의 2D geometry 정의를 feature 후보로 사용하고, 이미 저장한 DTW path로 자세를 정렬한다. 실제 tempo는 원래 timestamp와 path를 연결해 별도로 분석한다. Dobos의 방법은 비교 가능한 선행 방법론이지 현재 구현한 기본 정렬이 아니다.

예를 들어 각 투구에서 다음과 같은 시계열을 추출

$$
X_i(t)=
[\theta_{\text{elbow}},\theta_{\text{knee}},
\theta_{\text{shoulder}},d_{\text{wrist-hip}},\ldots]_t
$$

그다음 시간축을 정규화한 뒤 각 관절의 평균 궤적과 표준편차를 구할 수 있음.

결과는 다음과 같은 형태로 시각화 가능

여기서 중요한 것은 평균 각도뿐 아니라 어느 Phase에서 분산이 증가하거나 감소하는가임.

현재 자동 검출 이벤트는 onset, PKH, FS, BR*이며 BR*는 손목 속도 기반의 ball release proxy다. MER는 3D 어깨 외회전 이벤트이므로 현 2D pose로 검출했다고 간주하지 않는다.

우선 안정적으로 검출 가능한 이벤트만 사용하고, 나머지는 더 큰 구간으로 통합하는 것을 추천

시간 정렬 때문에 가려지는 실제 이벤트 간 간격뿐 아니라 `timestamp[path[k]]`로 만든 time map과 구간별 warp profile도 timing feature 후보로 둔다. 이 후보의 효용은 event duration만 사용한 경우와 비교해 검증한다. 현재 전체 구간 path는 pre-release classifier에 그대로 사용하지 않는다.

### 2. RQ2: Motion Difference와 Pitch Location의 연관성

**우리가 분석할 것: 투구 동작이 비슷한 투구끼리 최종 Pitch Zone도 비슷한가?**

> **현재 설계 기준(2026-11-05):** 실제 추출본에는 `game_pk`, `zone_source_raw` 등이 보고됐지만 투구별 실제 위치 좌표는 없는 것으로 파악했다. Game grouping은 검증된 `game_pk`를 우선 사용한다. RQ2는 원본 13-zone 범주를 기본으로 하고, 안쪽 9개 zone의 정규화된 대표 중앙점과 바깥쪽 4개 zone의 방향·outside 구분은 보조 공간 분석에 사용한다. 중앙점은 실제 공의 통과 좌표가 아니다. 주 검정과 RQ1 handoff의 최신 결정은 [설계 설명](project_design_detailed.md)과 [AI handoff](AI_HANDOFF_project_design.md)를 따른다.

논문으로부터 직접 가져올만한 방법론은 없지만 RQ1에서 만든 Feature와 정렬된 시계열을 그대로 활용가능.

예를 들어 특정 관절·Phase의 동작 차이를 다음과 같이 정의

$$
D_{ij}^{(k,p)}
=
DTW(X_i^{(k,p)},X_j^{(k,p)})
$$

\* (k\)는 관절 특징, \(p\)는 투구 Phase

이렇게 하면 투구 전체에 대한 하나의 거리뿐 아니라, 각 관절과 각 Phase에서의 동작 차이를 각각 계산가능 -> 이 값과 Pitch Location 사이의 관계를 조사하는 등의 방식 이용

예를 들어 같은 Zone에 들어간 투구 쌍과 다른 Zone에 들어간 투구 쌍의 Motion Distance를 비교
=> 그 결과 Arm cocking 구간의 팔꿈치 궤적 거리에서만 관계가 검출된다면, 해당 구간의 관절 움직임이 Pitch Location과 연관될 가능성을 제시할 수 있음.

다만 DTW를 관절마다 반복하면 비교 횟수가 많아지므로 다중검정 문제 발생 가능함

또한 한 투구가 여러 쌍에 반복 등장하므로 투구 쌍들을 독립표본으로 취급하면 안 됨. 투구 단위 라벨 셔플처럼 의존성을 보존하는 Permutation 절차를 고려해야함.

중요한 점은 DTW를 사용했다는 것만으로 RQ2가 시간적 인과관계를 분석하는 것은 아니라는 것. 
(여기서 DTW는 궤적의 유사성을 측정하기 위해서만 사용됨)

### 3. RQ3: Pitch Location Prediction

**우리가 분석할 것: RQ1과 RQ2에서 사용한 시계열 특징이 실제로 최종 투구 위치 예측에 도움이 되는가?**

**현재 설계(2026-11-06):** 한 투수의 FF에서 관측된 13-zone을 주 target, zone 안/밖을 보조 target으로 두고 회고적 pre-release 예측을 먼저 검토한다. 같은 cutoff·투구·game 분할에서 static snapshot, 순서 없는 여러 frame 요약, temporal summary, ordered sequence를 비교해 **시간적 정보의 추가 가치**를 확인한다. Online 예측과 여러 투수로의 확장은 후속 후보이며, 정확한 cutoff·feature selection·모델별 입력·평가 기준은 [설계 설명](project_design_detailed.md)과 [AI handoff](AI_HANDOFF_project_design.md)의 RQ3 절을 따른다. 아래 내용은 초기 feature 아이디어로 읽고 현재 합의와 다르면 이 문단과 연결 문서를 우선한다.

처음에는 복잡한 모델보다 Feature Engineering 기반 모델부터 시작

| Feature Group       | 구체적 예시                    |
| ------------------- | ------------------------- |
| Static Geometry     | 투구 특정 시점의 팔꿈치·무릎 각도       |
| 여러 frame의 순서 없는 요약 | 평균 각도, 범위, 궤적 표준편차 |
| Phase Geometry      | 착지 전후의 관절 상대 위치           |
| Temporal Timing     | 원래 timestamp의 이벤트 duration, 예측 시점까지 재계산한 DTW path의 time map·warp profile 후보 |
| Bone Features       | 어깨→팔꿈치, 팔꿈치→손목 상대 벡터      |
| Trajectory Features | 정규화된 관절 시계열 또는 DTW 거리     |

먼저 regularized multinomial logistic regression과 tree ensemble로 표 형태 입력을 비교하고, ordered sequence에는 작은 시계열 모델을 검토한다. Transformer는 표본과 앞선 모델의 결과가 뒷받침될 때 확장하며 ARIMAX는 현재 13-zone 분류 후보에서 제외한다.

특히 pre-release 예측을 목표로 할 때는 Ball Release 이후의 frame을 입력에서 제외하고, DTW 정렬·이벤트 계산·affine 보정에도 예측 시점 이후 정보가 사용되는지 점검해야 한다. 현재 전체 투구로 계산한 path를 앞에서 자르는 것만으로는 충족되지 않는다.

평가 시에는 단순히 Accuracy만 볼 게 아니라 클래스별 Recall, Macro-F1, Confusion Matrix도 확인 -> 특정 Pitch Zone에 샘플이 몰려 있을 가능성 고려

**+) Static Features Only vs Temporal Features Included**

정적인 관절 자세만 사용하는 모델보다 시계열 특징을 추가한 모델이 더 잘 예측하는가?
=> 이 비교를 통해 유의미한 결과가 확인되면, 우리 프로젝트에서 시간적 구조를 분석하는 것이 실제로 추가적인 가치를 갖는다는 근거로 사용 가능 (<u>반드시 필요한 baseline)</u>

---

## 연구의 타당성 보충을 위한 선행 연구 후속 조사

#### 1. 현재 선행연구에서 부족한 부분

| 보강할 부분                               | 관련 RQ   | 중요도   | 필요한 근거                                    |
| ------------------------------------ | ------- | ----- | ----------------------------------------- |
| 투구폼의 일관성 자체가 의미 있는 분석 대상인가?          | RQ1     | 높음    | 동일 투수의 반복 투구에 대한 변동성 연구                   |
| 투구폼 변동성과 Pitch Location 사이에 관계가 있는가? | RQ2     | 매우 높음 | 관절 운동과 투구 위치를 함께 분석한 연구                   |
| 어떤 관절과 투구 단계가 위치에 영향을 주는가?           | RQ2·RQ3 | 매우 높음 | Event-based Kinematics 및 예측 연구            |
| 최종 투구 위치를 어떻게 정량화해야 하는가?             | RQ2·RQ3 | 높음    | Pitch Location Accuracy·Consistency 평가 연구 |
| 중계 영상 기반 Pose로 유의미한 정보를 추출할 수 있는가?   | 전체      | 높음    | 단일 카메라·중계 영상 기반 운동학 연구                    |
| 복잡한 시계열 모델을 사용해야 하는가?                | RQ3     | 중간    | 기존 단순 모델과의 비교 근거                          |

#### 

#### 2. 추가적으로 검토하면 좋을 논문 목록

##### RQ1

- [Variability in baseball pitching biomechanics among various levels of competition](https://doi.org/10.1080/14763140802629958) Sports Biomechanics, 2009 
  -> 숙련된 투수일수록 투구 동작의 변동성이 작게 나타나는가?

##### RQ2 & RQ3

- [The relationship between variability in baseball pitching kinematics and consistency in pitch location](https://doi.org/10.1080/14763141.2019.1642378) Glanzer et al. · Sports Biomechanics · 2019 온라인 공개 / 2021 권호 수록 
  -> 3D Motion Capture에서 투구 동작의 변동성과 최종 투구 위치의 일관성 사이 연관성 분석

- [Kinematic Models for Pitch Location Metrics in Professional Baseball Pitchers](https://scholars.direct/Articles/sports-medicine/aspm-5-040.php?jid=sports-medicine) Archives of Sports Medicine, 2021 · 전문 공개
  -> 투구 자세의 어떤 기하학적 특징이 Pitch Location의 정확도와 일관성을 설명하는가?

- [Influence of Release Parameters on Pitch Location in Skilled Baseball Pitching](https://doi.org/10.3389/fspor.2020.00036) Frontiers in Sports and Active Living, 2020 · 오픈액세스
  -> 공이 투수의 손에서 떠나는 순간의 어떤 물리적 변수가 최종 Pitch Location을 결정하는가?

- [Baseball pitching accuracy: an examination of various parameters when evaluating pitch locations](https://doi.org/10.1080/14763141.2017.1332236) Sports Biomechanics, 2017
  -> 공이 떨어지는 위치를 어떤 지표로 정량화할 것인가?

- [Interpretable Pre-Release Baseball Pitch Type Anticipation from Broadcast 3D Kinematics](https://openaccess.thecvf.com/content/CVPR2026W/CVsports/papers/Bright_Interpretable_Pre-Release_Baseball_Pitch_Type_Anticipation_from_Broadcast_3D_Kinematics_CVPRW_2026_paper.pdf) CVPR Workshops, 2026 · 공개 PDF
  -> 야구 중계 영상으로부터 추정한 선수의 자세만으로 공이 던져지기 전에 구종을 예측할 수 있는가?
