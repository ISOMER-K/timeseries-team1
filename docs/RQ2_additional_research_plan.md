# RQ2 마무리와 RQ3 연구 계획

> **기준일: 2026-11-09.** RQ1·RQ2 중간 보고와 이후 대화를 반영한 후속 계획이다. 안/밖 비교에서도 유의한 결과가 없고 좌우·상하 분석도 뚜렷한 진전이 없다는 최신 보고를 반영했다. 결과는 담당자·사용자가 전달한 정보이며, 이번 문서 작성 과정에서 실제 분석 README·코드·결과 파일은 확인하지 못했다. 추가 보고에 없는 표본 수·효과크기·검정 방법은 미확인으로 남긴다.
>
> 기존 연구 원칙은 [설계 요약](project_design.md), RQ별 입력·평가 계약은 [AI handoff](AI_HANDOFF_project_design.md), 품질 점검은 [측정 품질·평가 계획](measurement_quality_and_evaluation_plan.md)을 따른다. 이 문서는 RQ3의 목표를 바꾸지 않고, 최신 결과에 맞춰 작업 순서와 비교 실험을 구체화한다.

## 1. 먼저 볼 작업 순서

| 순서 | 할 일 | 다음 단계로 넘길 것 |
| --- | --- | --- |
| 1 | 자료·zone·game split과 FS 경계의 품질 확인 | 사용할 수 있는 투구·특징·구간과 제외 이유 |
| 2 | 기존 timing 효과의 검정 방식과 안정성 확인 | 효과크기·confidence interval·game별 결과·event 조건별 변화 |
| 3 | 기존 null 결과 정리, FS→BR*의 분석 가능성과 정렬 영향 판단 | RQ2가 검사한 범위와 한계. 품질이 허용하면 소수의 후기 구간 요약 |
| 4 | Training game 내부에서 baseline과 작은 sequence 모델로 RQ3 pilot | 새로운 game 분할에서 동작 정보의 추가 가치가 보이는지 |
| 5 | 입력 표현별 대조 실험을 마무리하고 독립 평가 | Context 대비 pose, static 대비 temporal 정보의 기여와 한계 |

**RQ3로 넘어가는 조건은 RQ2에서 유의한 feature를 확보하는 것이 아니다.** 측정 품질·검정 단위·평가 독립성을 확인하고, 무엇을 검사했고 무엇은 판단할 수 없는지 전달하면 된다. 구체적인 threshold·검정 구현·모델 크기는 담당자가 실제 support와 pilot 결과를 보고 선택하고 근거를 기록한다.

## 2. 현재 결과와 해석 범위

담당자는 Cole의 **학습용 포심 최대 960투구·43경기**에서 우선 PKH→FS를 분석했다고 보고했다. RQ1의 두 정렬 방법 공통 표본 960투구와 RQ2의 검정별 유효 표본이 항상 같다는 뜻은 아니다. 안/밖·방향성 추가 분석의 실제 표본도 별도로 확인한다.

| 분석 | 전달받은 결과 | 지금 할 수 있는 해석 |
| --- | --- | --- |
| RQ1: 9개 특징의 변동 | 팔꿈치·어깨·손목은 FS→BR*에서 더 퍼지는 경향. 왼무릎의 구간 순위는 평활화에 민감 | 신뢰 가능한 특징·구간을 선별할 근거. 큰 분산이 zone 정보라는 뜻은 아님 |
| RQ1: 두 timing 정의 비교 | 검출 이벤트 duration과 DBA mapping 기반 duration이 특히 FS→BR*에서 다르게 나타남 | 정렬된 자세와 원본 timestamp의 timing을 각각 보존해야 함. 어느 쪽이 GT인지 검증한 결과는 아님 |
| RQ2: 같은 zone 쌍의 동작 유사성 | PKH→FS의 왼무릎·팔꿈치 각도, 손목–골반 거리에서 뚜렷한 근거 없음 | 검사한 특징·구간·거리 정의에서의 null 결과 |
| RQ2: 같은 zone 쌍의 tempo 유사성 | 평균 시간 차이는 같은 zone 63.84 ms, 다른 zone 69.36 ms. 차이 5.52 ms, 다른 세 항목과 함께 보정한 p=0.0261이라고 보고 | 작은 탐색적 신호. 효과크기·game·event 설정에 대한 안정성을 확인해야 함 |
| RQ2: context 확인 | 타석 방향을 맞춰도 timing 경향 유지. 볼카운트까지 맞추면 92투구만 남음 | Count까지 통제한 연관성을 확정할 수 없음 |
| RQ2: 대표 궤적과의 거리, 편차 방향 | 대표 동작 근처의 zone 집중, 팔꿈치·손목 편차와 상하·좌우 관계에 뚜렷한 근거 없음 | 현재는 동작이 일정할수록 위치도 일정하다는 주장을 뒷받침하지 못함 |
| RQ2: 13-zone별 평균 팔꿈치 편차 | Game·타석 방향을 고려한 전체 검정 p=0.9654라고 보고 | 해당 요약값에서 차이를 발견하지 못함 |
| RQ2: 안/밖 및 방향성 추가 분석 | 안/밖 유의성 없음, 좌우·상하도 뚜렷한 진전 없음 | 추가 보고의 feature·구간·효과크기·표본·보정 방식은 실제 결과에서 확인 필요 |

현재는 **일부 geometric summary에서 강한 위치 신호를 기대할 근거가 약해진 상태**다. 다만 개별 요약값의 검정으로 전체 궤적이나 관절 조합의 예측 가능성까지 판단할 수는 없다. 관계가 실제로 약한지, 요약 과정에서 정보가 줄었는지, 측정 불확실성이 컸는지는 후속 비교로 구분해야 한다.

Timing만 유의했다는 사실로 timing의 예측력이 geometry보다 강하다거나 DTW가 유용한 정보를 제거했다고 확정하지 않는다. 유의한 결과와 유의하지 않은 결과의 차이는 그 자체로 두 효과의 차이에 대한 검정이 아니다. [Gelman & Stern, 2006](https://sites.stat.columbia.edu/gelman/research/published/signif4.pdf)

## 3. RQ3 전에 반드시 확인할 것

### 3.1. 자료와 평가 독립성

- RQ2 결과·README·코드와 검정별 manifest를 받아 `pitch_uid`, `game_pk`, zone, event, QC, 정렬 방법 및 유효 pitch/game 수를 대조한다. 같은 투구의 여러 영상을 독립 투구로 세지 않는다.
- `zone_source_raw` 번호 체계를 확인하고 분석용 `zone_id`로 한 번만 변환했는지 점검한다. Picklebot 기준 안쪽 0–8, 바깥쪽 9–12라는 현재 정의와 일치해야 한다. 안/밖은 zone 범주이며 called strike/ball과 다르다.
- RQ2 결과를 RQ3 feature·cutoff 선택에 쓰려면 RQ2가 training game 안에서 수행됐는지 확인한다. Held-out game의 label을 이미 보고 후보를 바꿨다면 그 game은 독립 평가 자료가 아니다. 새 독립 game 확보 또는 탐색 평가로의 해석 변경을 기록한다.
- 안/밖·zone별 support와 QC 제외가 game·타석 방향·count·camera에 따라 크게 다른지 정리한다. 보고된 960투구·43경기를 RQ3의 확정 학습량으로 고정하지 않는다.

### 3.2. FS 경계의 급변과 정렬·요약 영향

RQ1 평균 궤적에서 여러 특징이 FS에서 동시에 크게 바뀌어 보였다. 이것은 오류 확정이 아니라 **원인을 확인할 신호**다.

1. 일부 투구의 원본 frame·timestamp와 정렬 전후 feature를 FS 양쪽에서 대조한다. Mapping의 반복·건너뜀, 구간 접합, 누락·보간, 관절 추적 전환을 확인한다.
2. 같은 투구·event 경계·feature 정의를 유지한 상태에서 event alignment와 DBA를 비교한다. 서로 다른 투구 집합의 결과를 정렬 효과로 설명하지 않는다.
3. 구간 평균이 달라지면 실제로 포함·반복된 원본 frame을 확인하고, 원본 timestamp에 따른 시간 가중 평균 등 정렬과 독립적인 요약을 함께 본다.
4. 확인된 문제를 수정하거나 영향을 받는 구간·특징을 제외한다. 모든 keypoint의 독립 GT를 새로 만드는 작업을 필수 조건으로 요구하지 않는다. Overlay·QC는 실패 점검이며 절대 정확도 검증이 아니다.

**넘길 결론:** 사용할 수 있는 feature·구간·정렬 정의, 조건에 민감한 항목, 제외 이유. 정렬 후 분산이 작다는 이유만으로 더 좋은 표현이라고 선택하지 않는다.

### 3.3. 기존 PKH→FS timing 결과의 안정성

- Game별로 `다른 zone 쌍의 평균 시간 차이 − 같은 zone 쌍의 평균 시간 차이`를 계산하고 **game을 같은 비중**으로 요약한다. 투구쌍 수 가중 결과는 sensitivity analysis로 분리한다.
- 같은 투구가 여러 쌍에 반복됨을 검정에 반영했는지 확인한다. Game 안에서 투구 단위 zone label을 섞는 permutation 등을 검토하고, 효과에는 game 단위 confidence interval과 game별 방향을 붙인다. Stand·count 차이로 label 교환 가능성이 깨지는지도 확인한다.
- 실제 FPS·timestamp와 event 검출의 불확실성을 보고, PKH/FS 경계를 주변 frame으로 바꾸거나 엄격한 event QC를 적용했을 때 효과가 유지되는지 확인한다. Perturbation 규칙은 결과를 보고 유리하게 고르지 말고 실행 전에 기록한다. 이는 정밀한 오차 모형이 아니라 sensitivity analysis다.
- 30 fps의 한 frame은 약 33 ms지만, 평균 효과가 그보다 작다는 이유만으로 기각하지 않는다. 반대로 보정 p값만으로 5.52 ms의 측정·예측 가치를 주장하지도 않는다.
- 원본 timestamp와 검출 이벤트로 계산한 duration을 주 timing 정의로 유지한다. Event를 고정했는데 정렬 방법에 따라 이 duration이 바뀐다면 정의·구현 문제부터 확인한다.

**넘길 결론:** 안정적인 연관성 후보인지, 불확실한 탐색 결과인지, 검정·품질 문제로 재해석했는지를 구분한다. 어느 결과이든 RQ3 pilot 진행은 가능하다.

### 3.4. RQ2가 실제로 검사한 구간

**RQ1의 주요 관찰은 FS→BR*이고 현재 RQ2의 주 비교는 PKH→FS**다. 앞 구간의 null 결과를 후기 구간까지 일반화하지 않는다.

- FS→BR*의 pose·event 품질과 유효 frame 수를 확인해 분석 가능성을 판단한다.
- 품질이 허용되면 팔꿈치·손목 등 동작상 근거가 있는 소수 특징의 event 값·변화량·구간 요약을 미리 정해 확인한다. RQ1에 근거한 추가 exploratory 분석임을 밝히고 다중비교를 다룬다.
- 짧은 구간·가림·BR* 불확실성 때문에 신뢰할 수 없으면 보류하고 이유를 기록한다. BR*는 실제 ball release의 GT가 아니다.
- 후기 구간을 분석하더라도 특정 유의 결과가 나와야 RQ2를 마치는 구조로 만들지 않는다.

**RQ3 진입 기준:** 위 필수 점검의 오류를 해결하거나 영향 범위를 제외하고, 구간 분석의 수행·보류 이유와 불확실성을 전달하면 충분하다. 문제가 남은 표현을 제외한 신뢰 가능한 입력으로 pilot을 시작할 수 있다.

## 4. 이미 수행한 분석은 어떻게 마무리하나

안/밖·좌우·상하 분석을 새 필수 실험으로 반복하지 않는다. 현재 결과에서 feature·구간·표본·통계량·보정·효과크기를 확인하고 null 결과를 남긴다. 오류나 중요한 누락이 확인된 경우에만 필요한 범위를 수정한다.

안쪽 9개 zone의 방향성 표현은 기존 계약을 유지한다. 포수 시점에서 x 중심은 좌→우 `-2/3, 0, +2/3`, y 중심은 하→상 `-2/3, 0, +2/3`이다. 명목상 중심점은 실제 `plate_x/plate_z`가 아니며 각 축은 세 단계의 범주다. 바깥 네 zone에는 중심점을 부여하지 않는다. 실제 분석이 이 정의를 따랐는지 미확인이라는 이유로 모든 검정을 다시 실행하지 말고 먼저 정의를 대조한다.

추가 feature·구간·다변량 omnibus·시간축 cluster 검정은 **명확한 미검사 가설이 있을 때의 선택 사항**이다. 유의성을 얻기 위해 분석을 계속 늘리지 않는다. Granger causality도 투구당 한 번 관측된 zone과 frame별 pose의 관계를 묻는 현재 주 분석으로 도입하지 않는다. [검정 정의](https://www.statsmodels.org/stable/generated/statsmodels.tsa.stattools.grangercausalitytests.html)

## 5. RQ3에서 검증할 질문

> 같은 투수의 pre-release 동작을 사용했을 때, 새로운 game의 관측 zone 예측에 정보가 추가되는가? 그 정보는 static 자세, 여러 frame의 분포, 실제 timing, 순서 있는 궤적 중 어디에서 오는가?

- 주 target은 **13-zone**, 보조 target은 같은 label에서 파생한 **안/밖**을 유지한다. RQ2 null 결과만으로 목표를 바꾸거나 13-zone 예측 성공을 전제하지 않는다.
- RQ2에서 유의하지 않은 feature도 측정 가능성과 동작상 근거가 있으면 후보로 유지한다. p값으로 일괄 탈락시키지 않는다.
- Timing 보존과 keypoint representation learning을 **서로 다른 가설**로 평가한다. RQ2의 timing 신호가 raw keypoint·LSTM·Transformer의 우위를 입증한 것은 아니다.
- 한 투수의 여러 game에 대한 결과이며, 다른 투수·구종·의도한 목표 위치·실제 위치 오차에 대한 주장으로 확대하지 않는다.

## 6. RQ3 초기 실험과 입력 표현 비교

### 6.1. 먼저 작은 feasibility 실험으로 시작

Training game 내부의 동일 group split에서 다음을 우선 비교한다. 최종 held-out game은 이 단계에서 열어보지 않는다.

| 비교 대상 | 입력·모델 예시 | 목적 |
| --- | --- | --- |
| Frequency prior | 학습 zone 빈도 | 불균형한 class 빈도만으로 얻는 기준 |
| Context-only | 투구 전 stand·count 등, regularized logistic regression | 동작 없이 상황 정보로 설명되는 정도 |
| Static와 unordered summary | 동일 관측 구간의 한 frame, 여러 frame의 순서 없는 요약을 같은 tabular 모델에 입력 | 관측 frame 수의 효과와 단순 baseline 확인 |
| Temporal summary | 검증된 duration·변화량 등을 같은 tabular 모델에 추가 | 소수의 해석 가능한 시간 정보로 충분한지 |
| 작은 sequence 모델 | 실제 시간축의 정규화 keypoint·mask·시간 정보, 작은 LSTM/GRU 또는 TCN 중 한 계열 | 수작업 요약 외의 sequence 정보가 있는지 |

모델 계열을 전부 실행할 필요는 없다. 작은 모델 한 계열과 제한된 학습 예산으로 시작하고, 정확한 규모·split 수·seed·평가 지표는 class/game support를 확인한 뒤 정해 기록한다. RQ3 표본은 품질·cutoff·label 조건에 따라 RQ2의 960투구와 다를 수 있다. 비교 실험 안에서는 공통 평가 투구를 맞춘다.

### 6.2. 정렬·timing·입력 표현을 분리하는 대조 실험

아래 E1–E4는 실험 구분이며, 기존 정규화 좌표 스트림 이름 A/A_uncal과는 별개다.

| 실험 | 입력 | 핵심 질문 |
| --- | --- | --- |
| E1 | DTW-aligned geometric sequence | 정렬된 자세 변화에 예측 정보가 있는가? |
| E2 | E1 + 원본 event duration·prefix time map 등의 timing | Timing을 명시적으로 보완하면 개선되는가? |
| E3 | 실제 시간축의 같은 geometric feature sequence | 같은 geometry라도 실제 진행 속도를 유지하면 유리한가? |
| E4 | 실제 시간축의 정규화 keypoint sequence | 선택한 angle·distance 외의 좌표 정보와 학습 표현이 도움이 되는가? |

- E1·E3·E4는 가능한 한 같은 모델 계열·비슷한 규모·학습 예산을 사용한다. 채널 수·길이 차이로 모델 용량이 달라지면 함께 기록한다. RQ2의 단순 거리 검정과 E4의 딥러닝 성능만 비교해서 입력 표현의 우위를 주장하지 않는다.
- E1 대 E2는 timing 추가, E1 대 E3는 정렬 표현의 영향, E3 대 E4는 입력 표현의 차이를 살핀다. E2 대 E3는 timing을 명시적으로 전달하는 방식과 물리적 시간축에서 전달하는 방식을 비교한다. 각 비교가 완전히 동일한 정보량·모델 용량을 보장하는 것은 아니므로 이를 명시한다.
- E2의 duration은 두 끝점이 cutoff 이전인 event 사이의 값만 사용한다. 예를 들어 FS cutoff에서 이후 BR*까지의 duration이나 전체 투구 duration을 입력하지 않는다. Timing 정의도 cutoff별로 기록한다.
- S(static)·U(unordered)·T(temporal summary)·Q(ordered sequence)의 기존 비교도 유지한다. E1–E4는 Q 계열을 구체화하는 축이다. 모델이 달라 생긴 성능 향상과 시간 순서의 가치를 혼동하지 않는다.
- 순서 자체의 기여를 더 확인할 필요가 있으면 동일한 frame·길이·mask를 가진 순서 제거 대조를 추가할 수 있다. 학습·평가 조건이 다른 단순 test-time shuffle은 분포 변화도 일으키므로 단독 근거로 쓰지 않는다.
- 초기 pose-only 비교 후 context+pose를 context-only와 비교한다. Context branch와 사용 범위는 표현별로 맞춘다.

### 6.3. 시계열의 시간을 보존하는 방법

여기서 raw keypoint란 **공간 정규화는 적용하고 시간 warping을 하지 않은 좌표**다. 영상 pixel 좌표를 그대로 입력한다는 뜻이 아니다.

- 고정 원점·몸통 scale과 camera 보정의 선택·QC는 기존 전처리 계약을 따른다. 보정 전후 비교가 필요하면 같은 투구로 수행한다.
- 원본 elapsed seconds 또는 delta-t를 보존한다. 불규칙한 간격·결측을 단순 frame index로 대체하지 않는다. 동일한 물리적 sampling rate로 resampling할 수는 있지만, 투구마다 전체 duration을 같은 길이로 늘이거나 줄여 timing을 없애지 않는다.
- 가변 길이는 padding·mask 등으로 처리하고 결측·보간 mask를 유지한다. 모델이 임의의 영상 잘림 길이·padding 패턴·QC 상태만으로 zone을 구별하는지 살핀다. 동작상 시작점부터 cutoff까지의 시간과 추출 파일의 임의 시작·끝을 구분한다.
- 모든 비교는 같은 관측 시작점·cutoff를 원칙으로 한다. Cutoff나 QC 때문에 평가 표본이 달라지면 공통 평가 집합과 전체 coverage를 함께 보고한다.

### 6.4. Pre-release와 평가 독립성

- PKH→FS를 우선 이른 cutoff 후보로 둘 수 있지만 RQ2의 p값만으로 확정하지 않는다. 품질이 확보된 후기 cutoff도 제한된 후보로 정해 training game 내부에서 비교한다.
- 전체 투구에서 얻은 DTW path를 잘라 prefix 입력으로 쓰지 않는다. E1/E2의 정렬·time map도 해당 cutoff까지의 입력으로 다시 계산하고 reference는 training fold에서 정한다.
- Event 확인에 전체 영상을 쓰는 retrospective 설정은 허용 범위와 미래 정보 사용을 명시한다. 실제 feature·평활화·정렬이 cutoff 이후 pose를 이용하지 않는지 별도로 점검한다. BR* 인접 frame의 불확실성도 반영한다.
- Scaling·imputation·reference·feature selection·hyperparameter와 cutoff는 training fold 내부에서 정한다. Game은 분할 단위이며 ID 자체는 예측 입력으로 사용하지 않는다. 기존 game affine의 fit 범위와 transductive 여부도 기록한다. [Grouped cross-validation](https://scikit-learn.org/stable/modules/cross_validation.html), [data leakage 지침](https://scikit-learn.org/stable/common_pitfalls.html)
- Zone·안/밖·명목상 중심점·투구 결과와 같은 label 또는 투구 후 파생값은 예측 입력에 넣지 않는다. Context는 해당 투구 전에 알 수 있었던 정보만 사용한다.
- 주 실험은 retrospective pre-release다. Online과 다른 투수 확장은 주 비교를 마친 뒤 별도 프로토콜로 다룬다.

## 7. 결과에 따라 어디까지 진행할 것인가

| 관찰 | 다음 판단 |
| --- | --- |
| E2가 E1보다 개선되고 실제 시간축 모델과 비슷함 | 명시적 timing 추가로 충분할 가능성. 더 복잡한 raw sequence 모델의 필요성을 별도로 판단 |
| E3가 E1보다 일관되게 개선됨 | 실제 시간축 보존의 가치에 대한 근거. 모델 용량·coverage 차이를 함께 확인 |
| E4가 E3보다 개선됨 | 선택한 geometry 외의 입력 정보·학습 표현의 추가 가치 후보. 원인을 representation learning 하나로 단정하지 않음 |
| Sequence가 static보다 좋지만 unordered summary와 비슷함 | 여러 frame을 본 이점은 있지만 순서의 추가 가치는 아직 불분명 |
| Context+pose가 context-only를 개선하지 못함 | 현재 조건에서 context를 넘는 동작 정보의 근거가 제한적 |
| Pilot의 개선이 특정 split·seed·저품질 game에만 나타남 | 품질·분포·학습 안정성의 구체적 원인을 점검하고 불안정 결과로 보고 |
| 제한된 진단과 사전에 정한 비교에서도 개선이 없음 | 모델 복잡도를 계속 늘리지 않고 현재 조건의 예측 한계와 null 결과를 정리 |
| 작은 모델에서 반복적 개선이 있음 | 입력 ablation·불확실성 평가를 우선 마무리. 추가 가설과 학습량이 뒷받침될 때 Transformer 등 확장 검토 |

초기 개선이 없을 때도 입력·label 오류, 학습 실패, 심한 희소 class 같은 구체적 문제는 점검한다. 이 점검을 유의한 결과가 나올 때까지 모델·cutoff를 계속 바꾸는 과정으로 만들지 않는다. 작은 모델 하나의 실패로 모든 시계열 모델이 불가능하다고 결론 내리지도 않는다.

최종 평가는 사전에 정한 동일 held-out game에서 수행한다. 후보 주 지표는 13-zone macro-F1이며 support에 맞게 정의를 고정하고, log loss·zone별 recall·confusion matrix·같은 평가 투구의 성능 차이와 game 단위 불확실성을 함께 보고한다. Class가 없는 game의 macro-F1을 무조건 평균하지 않는다. RQ1의 game 동일 비중 원칙을 비선형 분류 지표에 그대로 복사하지 말고 집계 규칙을 기록한다.

## 8. 인수인계 산출물과 완료 체크

### RQ2 담당자가 넘길 것

- [ ] 검정별 pitch/game 목록, 입력·코드·설정 버전과 실제 결과 경로.
- [ ] Null 결과를 포함한 질문별 표: feature·구간·target·효과크기·confidence interval·p값·보정·context 처리·해석 한계.
- [ ] Timing의 game/event/QC sensitivity 결과, FS 경계 및 정렬·요약 점검 결과.
- [ ] FS→BR* 분석의 수행·보류 이유, RQ3에서 사용 가능한 feature·구간·mask.
- [ ] 투구별 geometry·signed deviation·원본 timing·QC와 pitch/game ID의 연결. 실제 전달 파일명을 확인해 기록하고, 없는 파일명을 만들어 적지 않음.
- [ ] RQ3 held-out game 고정 시점과 기존 RQ2 label 탐색 범위.

### RQ3 담당자가 기록할 것

- [ ] Pilot 전에 target·cutoff 후보·split·공통 평가 표본·baseline·지표·학습 예산을 기록.
- [ ] RQ2 유의성으로 일괄 필터링하지 않고 QC·근거·training-only 비교로 후보 결정.
- [ ] S/U/T/Q와 E1–E4의 실제 수행 범위, 선택·생략 이유, 입력 시간 계보 기록.
- [ ] Context·timing·정렬·입력 표현의 paired 비교 결과와 불확실성 정리.
- [ ] 최종 모델·cutoff 선택 후 독립 평가, 성능 한계와 null 결과까지 공유.

**보고 문장 예시:** 현재 검사한 구간과 geometric summary에서는 zone 연관성의 뚜렷한 근거를 얻지 못했고 timing에 작은 탐색적 신호가 관찰됐다. 이에 RQ3에서는 시간 정렬과 입력 표현에 따라 예측 정보가 달라지는지 비교한다. 시간 정보와 전체 궤적이 static·context 기준에 추가 가치를 주는지는 새로운 game에서 평가하며, 개선이 없으면 현재의 한 투수·2D broadcast pose·관측 zone 조건에서 확인한 한계로 보고한다.

위 체크는 계획이며 실행 완료 표시는 아니다. 담당자는 실제 근거를 확인한 뒤 상태와 산출물 링크를 갱신하고, 변경한 선택의 이유를 다음 담당자와 팀에 공유한다.
