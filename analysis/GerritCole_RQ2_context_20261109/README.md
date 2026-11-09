# RQ2 PKH→FS 템포의 타석 조건별 비교

같은 경기 안의 두 투구가 PKH→FS에 걸린 시간의 절대 차이를 계산했다. 아래 효과는 **다른 zone 쌍의 평균 시간 차이 − 같은 zone 쌍의 평균 시간 차이**다. 양수면 같은 zone 쌍의 템포가 평균적으로 더 비슷했다.

| 표본 | 쌍을 만드는 조건 | 효과 | 개별 95% 신뢰구간 |
| --- | --- | ---: | ---: |
| 960개·43경기 | 같은 경기 | +5.52 ms | +1.88 ~ +9.24 ms |
| 같은 953개·43경기 | 같은 경기 | +5.96 ms | +2.25 ~ +9.85 ms |
| 같은 953개·43경기 | 같은 경기·타자 좌우 | +7.09 ms | +1.68 ~ +12.51 ms |
| 볼카운트 기록 670개·43경기 | 같은 경기 | +3.12 ms | −1.57 ~ +7.71 ms |
| 같은 92개·21경기 | 같은 경기 | −2.97 ms | −25.38 ~ +20.37 ms |
| 같은 92개·21경기 | 같은 경기·타자 좌우 | −5.51 ms | −28.94 ~ +18.95 ms |
| 같은 92개·21경기 | 같은 경기·타자 좌우·볼카운트 | −5.95 ms | −29.09 ~ +18.97 ms |

타자 좌우를 맞춰도 효과 방향이 유지됐다. 볼카운트가 있는 670개 가운데 정확한 타석 조건 안에서 같은 zone 쌍과 다른 zone 쌍이 모두 있는 투구는 92개였다. 이 92개에서는 조건을 맞추기 전부터 추정치가 음수였고 신뢰구간이 넓었다. 따라서 볼카운트를 맞췄기 때문에 방향이 바뀌었다고 해석할 근거가 부족하다. 현재 카메라 메타데이터는 960개 모두 `unknown`이다.

각 비교에서 두 종류의 쌍이 모두 있는 경기 또는 경기·타석 조건만 사용했다. 조건별 효과를 먼저 계산하고 같은 경기 안의 조건들을 동일 비중으로 평균한 뒤, 경기별 평균을 다시 동일 비중으로 요약했다. 경기 단위 복원추출 4,000회의 개별 95% 백분위 구간을 표시했다. 조건 비교용 신뢰구간은 별도로 계산했으므로 기존 주 검정의 신뢰구간과 끝점이 조금 다를 수 있다. 정확한 볼카운트 조건에서는 26개 하위 그룹에 같은 zone 쌍 33개와 다른 zone 쌍 90개가 있었다.

[조건별 효과 그림](figures/tempo_context.png) · [요약 표](tables/summary.csv) · [경기별 효과](tables/by_game.csv) · [투구별 포함 여부](tables/pitch_support.csv)

```powershell
python analysis/analyze_rq2.py --context-labels data/preprocessed/GerritCole_v2_no_affine/data/labels/labels_context.csv --train-manifest data/splits/Gerrit_Cole_FF_split_v1/train_manifest_v1.csv --rq1-dir analysis/GerritCole_RQ1_results_20261109 --output-dir analysis/rq2_context_repeat
```
