# FMPT RQ1·RQ2와 Finding 1

[실행 안내와 최종 경기 분할](../../analysis/fmpt/README.md) · [최종 결과 CSV](../../analysis/fmpt/results/)

RQ1은 구종별 C9 평균 궤적과 퍼짐을 확인한다. RQ2는 같은 학습 경기 안에서 구종을 비교해 평균 차이와 경기별 방향을 확인한다. 아래 각도는 PKH–FS 중반의 RQ2 경기 내 평균 차이다.

| 투수와 비교 | 대표 관절 | 관찰된 차이 | 같은 방향 | BH 보정 후 유의한 지표 |
| --- | --- | --- | ---: | ---: |
| 다르빗슈 FF–ST | 투구 어깨 | 스위퍼가 포심보다 2.44° 작음 | 53/63경기 | 7/28 |
| 다르빗슈 FF–SL | 투구 어깨 | 슬라이더가 포심보다 3.66° 작음 | 42/50경기 | 17/28 |
| 다르빗슈 ST–SL | 투구 어깨 | 슬라이더가 스위퍼보다 0.09° 큼 | 15/29경기 | 0/28 |
| 쿠에토 FF–SL | 앞다리 고관절 | 슬라이더가 포심보다 9.83° 작음 | 18/18경기 | 8/28 |
| 쿠에토 FF–SI | 앞다리 고관절 | 싱커가 포심보다 3.19° 큼 | 5/7경기 | 기술통계 |
| 쿠에토 SL–SI | 앞다리 고관절 | 슬라이더가 싱커보다 14.15° 작음 | 12/13경기 | 16/28 |

쿠에토는 슬라이더 비교에서 글러브 쪽 팔꿈치·어깨, 투구 어깨, 앞다리 무릎 등에서도 차이가 있었다. 대표 관절을 고른 기준은 여러 경기에서 같은 방향이 반복되는지였다. RQ3는 [별도 모델 평가](https://github.com/jhkim23/timeseries-team1/blob/cd61b6550c3e1d190b417e2fb09d7d21f6f30656/analysis/rq3_modeling/reports/multi_v3/README.md)에서 전체 C9 자세 정보를 썼다.

## Finding 1 · 다르빗슈 포심과 슬라이더

2019–2023년 최종 학습 표본은 77경기 613구다. 이 가운데 두 볼 그룹을 비교할 수 있었던 47경기에서, 스트라이크 수를 맞췄을 때 2–3볼의 슬라이더 비율이 0–1볼보다 **33.7%p** 높았다. 착지 기준으로 제외된 투구까지 포함한 비교에서는 **30.7%p** 높았다. [경기 내 비율 차이](../../analysis/fmpt/results/darvish_ff_sl/ff_vs_sl_count_within_game.csv)

최종 학습 표본에서 볼·스트라이크 카운트, 타자 좌우, 주자 유무, 아웃 수, 이닝, 점수 차 중 **카운트만** Holm 보정 후 유의했다(p < 0.001). 팀의 모델 비교는 검증 세트에서 전체 상황 AUC 0.70, 카운트만 0.69, 카운트 제외 0.54를 기록했다. [상황 변수 비교표](../../analysis/fmpt/results/darvish_ff_sl/ff_vs_sl_context_specifications.csv) · [모델 검증 결과](https://github.com/jhkim23/timeseries-team1/blob/cd61b6550c3e1d190b417e2fb09d7d21f6f30656/analysis/rq3_modeling/reports/multi_v3/README.md)
