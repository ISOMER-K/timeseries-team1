# RQ2 추가 탐색 | 구역별 오른팔 팔꿈치 각도

PKH→FS 구간에서 오른팔 팔꿈치가 대표 궤적보다 평균적으로 얼마나 더 펴졌거나 굽혀졌는지가 13개 zone에 따라 달라지는지 비교했다. 기존의 같은 zone 쌍 유사성 비교와 상하 방향의 선형 비교에 이어, 특정 구역에서만 평균 편차가 달라지는 형태도 포함해 전체 차이를 살폈다.

학습용 **960개 투구·43경기**가 포함됐다. 구역별 표본은 17~216개다. 경기와 타석 방향을 먼저 고려한 뒤 zone을 추가했을 때 설명된 나머지 변동의 비율은 **0.593%**였다. 경기·타석 방향 안에서 투구 단위로 9,999회 섞은 전체 검정의 **p=0.9654**였다. 현재 구간의 구역별 평균 팔꿈치 각도 편차에서 뚜렷한 관계를 확인하기 어려웠다.

- 각 투구의 값은 기존 DBA 기준 30점에서 계산한 오른팔 팔꿈치 각도의 평균 부호 편차다. 양수는 대표 궤적보다 화면상 내각이 평균적으로 더 컸다는 뜻이다.
- 경기·타석 방향을 결합한 하위 그룹의 평균을 제거한 후 zone을 13개 범주로 추가했다. 투구별 가중치는 해당 경기의 분석 투구 수의 역수다. 순열에서 하위 그룹별 투구 수와 zone 분포를 유지했다.
- 그림의 0은 조정한 13개 구역 효과의 산술평균이다. 각 점은 그 기준 대비 추정 편차, 선은 경기 단위 복원추출 4,000회에서 얻은 개별 95% 구간이다. 전체 검정이 이번 탐색의 비교 기준이며, 구역 쌍마다의 유의성 검정은 범위에 포함하지 않았다.

[구역별 그림](figures/elbow_zone_means.png) · [전체 검정](tables/summary.csv) · [구역별 추정치와 표본 수](tables/by_zone.csv) · [투구별 포함 여부](tables/pitch_support.csv)

```powershell
python analysis/analyze_rq2.py --elbow-zone-labels data/preprocessed/GerritCole_v2_no_affine/data/labels/labels_context.csv --train-manifest data/splits/Gerrit_Cole_FF_split_v1/train_manifest_v1.csv --rq1-dir analysis/GerritCole_RQ1_results_20261109 --output-dir analysis/rq2_elbow_zone_repeat
```
