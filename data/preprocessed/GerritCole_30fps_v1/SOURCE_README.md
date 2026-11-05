# Gerrit Cole 2D pose 전처리 결과 (30fps 통일)

## 들어 있는 것
| 파일 | 내용 |
|---|---|
| `preprocess/pose_30fps.npz` | **좌표 전체** (단계 3 대상 5,036개 투구). `preprocess/pose_io.py`로 읽음 |
| `preprocess/tables/s4_events.csv` | **이벤트 기록** (투구 1개당 1행, 5,381행) |
| `preprocess/tables/s1_selection.csv` | 단계 1: 전체 6,131개 영상의 유지/제외, 제외 사유, 분석 세트 |
| `preprocess/tables/s2_summary.csv` | 단계 2: 영상별 정제 통계 (결측·보간·이상치 비율 등) |
| `preprocess/tables/s3_summary.csv` | 단계 3: 영상별 원점(px), 크기 L(px)과 출처, 빠른/느린 무리 |
| `preprocess/tables/s4_interval_ranges.csv` | 시즌별 구간 시간 중앙값·robust SD·허용 범위 |
| `preprocess/tables/s3_validation.csv`, `s3_method_choice.json` | 카메라 보정 4방식 검증 결과 (결론: 보정 없음) |
| `preprocess/dtw/s5_dtw_summary.csv`, `preprocess/dtw/s5_dtw_path.npz` | **단계 5 DTW 시간 정렬** 결과 (자른 구간, 대응 경로, 정렬 성공 여부) |
| `preprocess/figures/` | 이벤트 검출 점검 그림, 구간 시간 분포, DTW 정렬 전·후 |
| `preprocess/` | 실행한 코드 전체, `run_pipeline.py`가 현재 실행 진입점 |

## 좌표 읽기
```python
import sys; sys.path.insert(0, "preprocess")
from pose_io import load_pose
import pandas as pd
pose = load_pose("preprocess/pose_30fps.npz")            # {video_id: {...}} 1초 내외
ev = pd.read_csv("preprocess/tables/s4_events.csv").set_index("video_id")

vid = "play-00002aeb-449a-41ec-a36d-e7d7e4c0498f"
r = pose[vid]
r["A"]                 # (프레임, 12관절, 2) 정규화 좌표
A_release = r["A"][int(ev.loc[vid, "br_idx"])]   # 릴리스 순간 자세
```
영상별 npz 파일로 풀려면: `python preprocess/pose_io.py unpack preprocess/pose_30fps.npz <새_복원_폴더>`

### 영상별 항목
| 키 | 모양 | 뜻 |
|---|---|---|
| `A` | (T,12,2) | 정규화 좌표. 원점 = 다리 최고점 프레임의 골반 중심, 단위 = 몸통 길이, x 오른쪽 +, **y 위쪽 +**. 결측은 NaN. 정밀도 0.001 몸통 길이(≈0.15px) |
| `valid` | (T,12) | 좌표가 있으면 True |
| `interpolated` | (T,12) | 짧은 결측을 보간으로 채운 값이면 True |
| `removed_reason` | (T,12) | 0 정상, 1 추적 끊김 구간, 2 저신뢰(<0.3), 3 튀는 점, 4 원본 결측 |
| `frame_keep` | (T,) | 단계 2에서 선택한 연속 구간 안의 프레임 |
| `timestamps_sec` | (T,) | 원본 영상 시각(초) |
| `frame_indices` | (T,) | 원본 영상 프레임 번호 (60fps 원본은 짝수 프레임만 남김) |
| `fps`, `origin_px`, `L_px` | | 프레임률, 원점 픽셀 좌표, 몸통 길이(px) |

관절 순서: 왼어깨, 오른어깨, 왼팔꿈치, 오른팔꿈치, 왼손목, 오른손목, 왼엉덩이, 오른엉덩이, 왼무릎, 오른무릎, 왼발목, 오른발목 (COCO 5–16)

픽셀 좌표 복원: `x_px = A_x·L_px + origin_px[0]`, `y_px = origin_px[1] − A_y·L_px`

## 이벤트 표 (`s4_events.csv`) 주요 열
- 이벤트 4개: `onset`(동작 시작), `pkh`(다리 최고점), `fs`(앞발 착지), `br`(릴리스)
  - `*_idx`: 좌표 배열의 행 번호 → `A[br_idx]`
  - `t_*`: 원본 영상 시각(초), `*_frame`: 원본 프레임 번호
- `fail`: 검출 실패 사유 (빈칸 = 성공)
- `d_*_ms`: 구간 시간(ms), `ok_*`: 시즌별 범위(중앙값 ± 4·robust SD) 안이면 True
- 사용 여부
  - `step3_target`: 검출 성공 + 최고점→릴리스 범위 안 (좌표가 `preprocess/pose_30fps.npz`에 있는 투구)
  - `use_release_align`: 릴리스 기준 −1.2~0초 정렬 가능
  - `use_phase_norm`: 동작 시작→최고점→릴리스 구간 정규화 가능
  - `use_stance_norm`: 준비 자세 0.25초 확보
- `analysis_set`: main_FF_2022_23 / compare_2016_17_30fps / extension_60fps / other

## DTW 시간 정렬 (단계 5)
- 기준 영상: 4개 이벤트가 모두 있는 영상 중 가장 짧은 `play-e5e179f9-ca50-4739-96aa-d81f04997cb8` (77프레임, 2.57초).
  기준 시간축에서 이벤트 위치: 동작 시작 1, 최고점 12, 착지 36, 릴리스 40
- 방법: 기준 영상의 프레임마다 대상 영상의 프레임 하나를 대응 (시작·끝 자유, 한 걸음에 0~3프레임 전진, 0 전진은 연속 불가).
  대응된 첫/끝 프레임에서 대상 영상을 자름
```python
from pose_io import load_pose, dtw_aligned
pose = load_pose("preprocess/pose_30fps.npz")
ids, A_warped, cut, info = dtw_aligned(pose, "preprocess/dtw/s5_dtw_path.npz")
A_warped      # (5036, 77, 12, 2) 기준 시간축으로 맞춘 좌표 → 같은 프레임 번호끼리 비교 가능
cut[vid][0]   # 원래 시간축 그대로 자른 구간 좌표 (길이는 영상마다 다름)
```
- `s5_dtw_summary.csv`: `cut_start_idx`/`cut_end_idx`(자른 지점, 좌표 배열 행 번호), `t_cut_*`, `cut_len`, `dtw_cost`,
  `*_ref_err`(대상 영상 이벤트가 기준 시간축에서 기준 이벤트와 어긋난 프레임 수), `dtw_ok`(최고점·릴리스 ±5프레임 + 비용 상위 1% 제외),
  `start_at_edge`(자른 시작이 영상 첫 프레임 → 동작 시작 부분이 영상에 없을 수 있음)
- 템포 정보는 `A_warped`에서 사라지고 경로(`path`)와 `cut_len`에 남음

## 알아둘 점
- 60fps 원본은 짝수 프레임만 남겨 30fps로 통일 → 이벤트 시각 정밀도 ±33ms
- 카메라 보정은 4방식 모두 검증 기준 미달 → 좌표는 보정 없이 제공. 경기 간 구도 차이는 분석에서 경기 내 중심화·경기 랜덤효과로 처리 권장
- 기존 `preprocess/run_all.sh`는 백업 후 `preprocess/run_pipeline.py`로 대체함. 실행 계획은 `python preprocess/run_pipeline.py "<raw>" "<새 출력>" --dry-run`으로 확인. 전체 실제 전처리는 아직 미검증이며, 상세 변경은 `preprocess/README.md` 참고


### 분석 세트 설정

현재 구종·시즌 조건은 `preprocess/analysis_config.json`에서 관리한다. 기본값은 기존 조건과 같다.
다른 설정은 `run_pipeline.py`의 `--config`로 지정하며, 실제 실행 조건은 결과 폴더의
`analysis_config_used.json`에 기록된다. 이는 분석 세트 배정 조건이며 입력 전체 필터는 아니다.
상세 설명은 `preprocess/README.md` 12절을 참고한다.


### 여러 투수 자료 실행

`run_pipeline.py`는 `pitcher` 열별로 독립 처리한다. 한 명이면 기존 출력 구조를 유지하고,
여러 명이면 `by_pitcher/` 아래 투수별 결과와 `pitcher_runs.json` 대응 목록을 만든다.
개별 단계 코드는 한 투수용이므로 혼합 자료는 전체 진입점으로 전달한다.
각 투수의 DTW 기준축은 서로 다르다. 상세 검증·한계는 전처리 설명서 13절 참고.


### 코드 단계 번호

실행 순서에 맞춰 이벤트 코드는 `s3_events.py`, 정규화 코드는 `s4_normalize.py`로 변경했다.
기존 배포 결과와 호환되도록 `s4_events.csv`, `s3_summary.csv`, `step3_target` 등
결과 파일·열 이름은 유지했다. 위의 기존 결과 설명에 나오는 단계 번호는 과거 명칭이다.


## 현재 폴더 구성

전처리 코드·설정·테스트와 기존 전처리 결과는 `preprocess/` 아래에 모았다.
`preprocess/tables/`는 전처리 표, `preprocess/figures/`는 기존 이벤트·DTW 점검 그림,
`preprocess/dtw/`는 정렬 경로, `preprocess/pose_30fps.npz`는 압축 좌표다.
관절 각도 탐색·품질 요약·DTW 전후 비교 분석은 `analysis/rq1/`에 유지한다.
이동 전 파일명·내용은 유지했으며 기존 분석 그림·표와 과거 해시 메타정보는 변경하지 않았다.
