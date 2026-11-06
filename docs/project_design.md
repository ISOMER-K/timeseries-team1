# 투구 동작 시계열 연구 설계 요약

> 2026-11-06 기준. 팀이 합의한 연구 방향을 공유하는 설계안이다. 구체적인 수치와 구현 방법은 실제 데이터를 확인한 뒤 정한다. 구현 현황과 feature별 계산 후보는 [AI handoff](AI_HANDOFF_project_design.md), camera·occlusion·zone label과 평가 독립성의 점검 절차는 [측정 품질·평가 계획](measurement_quality_and_evaluation_plan.md)에 정리했다.

**설계와 코드가 다르면 이 문서에 담긴 연구 원칙을 기준으로 작업한다.** 기존 전처리 코드와 README는 현재 구현된 내용을 설명한다. 이를 근거로 설계가 바뀌었다고 보지는 않는다. Affine·DTW·feature·모델처럼 아직 결정하지 않은 사항은 담당자가 실제 자료를 비교해 정한다. 연구 원칙을 수정할 때는 근거를 기록하고 팀에 공유한다. 역할별 확인 항목은 [팀 작업 체크리스트](team_execution_checklist.md)에 있다.

## 연구 질문과 진행 순서

같은 투수가 던진 포심(FF)의 2D pose 시계열로 다음을 살핀다.

- **RQ1 — Motion consistency:** 투구 사이에서 어느 관절·동작 구간의 자세와 timing이 얼마나 달라지는가?
- **RQ2 — Motion–location association:** 관측된 동작 차이가 최종 pitch location과 연관되는가?
- **RQ3 — Classifier modeling:** release 이전 동작이 최종 13-zone 예측에 도움이 되는가? 특히 static 자세에 비해 **시간에 따른 움직임**을 사용하면 추가 예측 정보가 있는가?

작업은 **① 원본·정규화·DTW 대응 정보 보존 → ② 포심 feature engineering → ③ RQ1 → ④ RQ2 → ⑤ RQ3** 순서로 진행한다. 투구 약 3,000개는 확보 목표이며, 실제 유효 표본 수는 아직 확인하지 못했다. 팀이 전달한 새 추출본의 필드 목록에는 `game_pk`, `zone_source_raw`, `pitch_result_source`와 품질·이벤트 정보가 있다. 이 checkout에는 추출 예시 100개와 기존 Cole 전처리 완료본이 있으나 새 코호트의 필드 값과 누락률은 확인해야 한다.

## 1. 데이터와 정규화

원본 17개 keypoint의 좌표·confidence·timestamp·frame index를 보존한다. 전처리한 12개 관절, 품질 mask, 이벤트, DTW path도 `video_id`로 연결할 수 있어야 한다. DTW 이전 시계열을 복원할 수 있어야 하며, 정렬된 frame 번호를 실제 시간으로 해석해서는 안 된다. 원본 보존에 필요한 코드 변경은 전처리 담당자가 후속 작업으로 진행한다.

경기는 실제 추출본의 **`game_pk`로 우선 구분**한다. 같은 `pitch_uid`에 영상이 여러 개 연결되어 있어도 하나의 투구로 세고, 모두 같은 game 분할에 둔다. `game_pk`가 없거나 다른 식별 정보와 충돌할 때만 `pitcher_mlbam_id + game_date`를 검토용 proxy로 사용한다. 식별이 모호한 기록은 확인 전까지 주 분석에서 제외한다. 같은 game 안에서도 `camera_view`에 따라 Camera 보정 단위가 달라질 수 있다.

같은 투수의 투구를 비교할 때는 **PKH 시점의 골반 중심을 고정 원점**으로 삼고, **투구별 준비 자세에서 구한 고정 몸통 길이를 scale**로 사용한다. game마다 다른 중계 카메라의 영향을 줄이기 위해 game 단위 affine 보정을 검토한다. **game 간 비교에서는 보정 좌표 `A`를 주 분석 후보로 사용**하되, 보정 전 좌표 `A_uncal`도 민감도 분석에 남긴다. 보정 방식으로 `none`을 선택했다면 `A`는 보정 전 좌표와 같으므로 camera 차이를 제거했다고 주장하지 않는다. affine 보정에 따라 angle·length가 바뀌는 것은 의도한 시점 보정의 결과일 수 있다. 다만 실제 3D 시점 차이를 완전히 복원한다고 가정해서는 안 된다. game 간 차이가 줄어든 경우에도 같은 game 안의 투구별 차이가 지나치게 사라지지는 않았는지 확인한다.

현재 이벤트의 `BR*`는 손목 속도를 바탕으로 추정한 시점이다. 실제 ball release를 직접 측정한 값은 아니므로, 이벤트 품질과 사용할 수 있는 예측 시점을 따로 확인한다.

## 2. Feature engineering 방향

**정규화한 keypoint 궤적과 해석 가능한 2D geometry feature를 모두 만든다.** 처음부터 후보를 몇 개로 좁히지 않는다. 계산법과 가설을 설명할 수 있는 후보를 폭넓게 등록하고 계산한다. 후보군에는 다음이 포함된다.

| 후보군                     | 포함할 내용                                                                                    |
| -------------------------- | ---------------------------------------------------------------------------------------------- |
| Keypoint·relative geometry | 12개 관절의 정규화 좌표, bone vector, 손목·발목의 어깨/골반 대비 위치, 몸통·팔 방향의 2D proxy |
| 선행연구의 2D geometry     | Osawa et al. Table 1에 이름이 명시된 angle 8개, distance 6개, ratio 1개, area 8개              |
| 동작 변화                  | 신뢰 가능한 이벤트에서의 자세, 이벤트 사이 변화량, 구간별 궤적 요약                            |
| 실제 timing                | 원래 timestamp로 계산한 이벤트 간 duration과 구간별 tempo                                      |
| DTW 유래 timing            | 기준 동작 지점에 도달한 실제 시간을 나타내는 time map, 요약 warp profile                       |
| 관절 간 협응               | 손목 궤적과 팔·하체 동작의 공변화 등 가설을 명시한 조합                                        |

`wrist-based release proxy`, `projected trunk tilt`처럼 2D 관측으로 만든 변수는 실제 ball release parameter나 3D 관절 운동으로 취급하지 않는다. 순간 가속도·jerk처럼 시간 해상도가 낮을 때 추정 오차가 커지기 쉬운 변수는 품질을 확인한 뒤 탐색적으로만 도입한다.

각 feature의 **이름·수식·사용 관절·시간 구간·좌표계·결측 처리·단위·선행연구 또는 가설·품질 결과·최종 결정 이유**를 기록한다. 선행연구에 없는 feature도 탐색할 수 있다. 다만 중요하다고 주장하려면 이론적 근거나 별도 데이터에서 재현된 결과를 제시한다.

## 3. Feature selection과 RQ별 사용

*p*값 하나나 분산의 크기만으로 feature를 고르지 않는다. 다음 순서로 검토한다.

1. **측정 가능성:** 결측·보간·비정상적인 jump와 이벤트 품질을 확인한다. affine 보정 방식이나 game이 달라질 때 값이 얼마나 바뀌는지도 살핀다.
2. **RQ1:** feature별로 시점과 구간의 분산을 살피고, 같은 game 안의 차이와 game 간 차이, 실제 timing 차이를 구분한다. 관절별 분산이 크더라도 관절 간 협응 덕분에 손 궤적이 안정적이라면 의미 있는 결과일 수 있다.
3. **RQ2:** 원본 13-zone label을 보존한다. Zone 번호의 차이는 공간 거리가 아니므로, 좌우·상하 경향을 살필 때만 안쪽 9개 zone에 strike zone 안에서 정의한 대표 중앙점 좌표를 붙인다. 바깥쪽 4개 zone에는 방향과 `outside` 여부만 부여한다. 같은 zone으로 간 투구들의 동작이 서로 다른 zone으로 간 투구들보다 비슷한지 살핀다. 대표 궤적에 가까운 투구의 zone 분포가 더 모이는지, 특정 구간의 **방향 있는 편차**가 좌우·상하 zone과 관련되는지도 확인한다. 효과크기·불확실성·game별 차이를 함께 보고, 여러 관절·시점을 탐색했다면 다중검정을 다룬다. 연관성이 나타나도 인과관계나 제구 정확도의 증거로 해석하지 않는다.
4. **RQ3:** 13-zone을 주 target, zone 안/밖을 보조 target으로 둔다. 회고적 pre-release 분석을 주 실험으로 하고, online 예측은 후속 확장으로 검토한다. 같은 cutoff·투구·game 분할에서 **한 시점의 static 자세 → 시간 순서 없는 여러 frame의 요약 → 변화량·duration 같은 temporal summary → 순서 있는 궤적**을 비교한다. 위치 빈도와 투구 전 context를 baseline으로 삼아 pose가 추가 정보를 주는지 확인한다. 통계 모델부터 시작하고, 시계열 신경망과 Transformer는 표본과 검증 결과를 보고 확장한다. ARIMAX는 현재의 13-zone 분류 모델군에서 제외한다.

RQ1에서는 정렬된 자세 시계열과 **정렬 전 실제 시간**을 함께 분석한다. RQ2로 넘길 때는 변동이 큰 구간의 요약뿐 아니라 투구별 signed deviation, 궤적 이탈량, 실제 timing 편차와 QC 정보도 포함한다. 담당자는 RQ1 결과와 품질을 바탕으로 최종 후보를 조정하고 근거를 남긴다. RQ3의 pre-release 입력에는 예측 시점 이후의 정보가 섞이면 안 된다. 현재 코드는 전체 구간으로 DTW path를 계산하며, 그 path의 앞부분만 잘라서는 이 조건을 충족하지 못한다. 필요하다면 예측 시점까지의 frame만으로 path를 다시 계산한다.

RQ2에서 찾은 zone 관련 구간을 바탕으로 RQ3 feature·cutoff를 고른다면, **RQ2를 탐색하기 전에 RQ3 평가용 game을 분리**해야 한다. 후보를 고를 때는 학습 game의 결과만 사용한다. 평가용 game의 zone 관계를 보고 모델을 설계했다면 그 game의 결과를 독립 검증으로 해석하지 않는다.

## 다음 확인 사항

- 새 전처리 완료본에서 포심·`game_pk`·zone label의 실제 수량과 품질을 확인하고, `pitch_uid`가 영상 자산과 제대로 연결되는지 살핀다. 현재 `data/`의 기존 Cole 완료본과 추출 예시 100개를 새 코호트로 간주하지 않는다.
- affine 보정과 이벤트 검출 때문에 실제 투구 차이가 사라지거나 미래 frame의 정보가 사용되지는 않는지 확인한다.
- feature 후보와 계산식을 registry에 확정한다. feature 품질과 선택 기준의 구체적인 수치는 데이터 pilot 이후 정한다.
- RQ2의 위치 표현은 위에서 정한 방식을 따른다. zone mapping·표본 분포·game별 비교 가능성은 확인이 필요하다. RQ3의 모델별 입력 후보·feature selection·평가 절차는 [설계 설명](project_design_detailed.md)과 [AI handoff](AI_HANDOFF_project_design.md)에 정리했다. 정확한 cutoff, 품질 기준, 모델 규모와 주 평가 지표는 실제 zone·game 분포를 본 뒤 근거를 남겨 확정한다.
- 먼저 한 투수의 FF로 시작한다. 다른 투수 자료가 확보되면 **투수 간 동작 차이**, 투수별 모델과 pooled 모델의 비교, 새로운 투수에 대한 일반화를 별도 연구로 확장할 수 있다.

## 참고 자료

- [기존 연구계획서](baseball_pose_research_plan_updated.md)와 [related work 정리](TS_related_work_analysis_and_research_scope_consolidation.md)는 배경 자료다. 기존 계획서의 영상 규격·정규화·시간 정렬에 관한 일부 전제는 현재 코드와 이번 합의 내용이 다르다. 그럴 때는 이 문서에 기록된 현황과 결정을 우선 확인한다.
- [Osawa et al., 2025](https://doi.org/10.3390/app152212155): 2D pose geometry 후보의 출처. 초록의 33개와 달리 Table 1에서 이름을 확인할 수 있는 항목은 23개다.
- [Glanzer et al., 2021](https://pubmed.ncbi.nlm.nih.gov/31449438/): pitching kinematics variability와 pitch location consistency의 관계.
- [Kusafuka et al., 2020 — release parameters](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.00036/full): ball release parameter와 위치의 관계. 손목 proxy의 직접 검증은 아니다.
- [Kusafuka et al., 2020 — hand dynamics](https://www.frontiersin.org/journals/sports-and-active-living/articles/10.3389/fspor.2020.579377/full): 관절 간 협응과 손 움직임의 안정성.
