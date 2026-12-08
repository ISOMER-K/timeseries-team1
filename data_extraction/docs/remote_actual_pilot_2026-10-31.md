# 원격 실제 MLB 파일럿 검증 — 2026-10-31

## 결론

실제 메타데이터 → MLB StatsAPI → Baseball Savant Statcast → Parquet 검증/리포트 → 카탈로그 추출 dry-run 경로는 원격 데이터로 끝까지 동작했다. 200개 투구 모두 StatsAPI의 고유 `playId`로 경기와 투구를 복원했고, 200개 모두 Statcast CSV에서 게임·타석·투수·투구번호를 교차 확인했다. 전체 13개 Statcast Zone 코드도 파일럿에 모두 나타났다.

**아직 전체 GPU pose 추출은 시작하지 않는 것이 좋다.** 실제 영상 2개에서 Raw Pose는 만들어졌지만 QC pass는 0/2이고 둘 다 카메라 시점과 트래킹 위험이 미확인이라 review다. `pre_release_ready`도 0이다. 일반 시계열 탐색에 쓸 수 있는 `analysis_ready`는 2개, Zone 분석에 쓸 수 있는 투구는 189개다. 다음 단계는 두 영상의 카메라/트래킹 QC 검토와 릴리스 이벤트 경계 확인, 이어서 10–20개 소규모 영상 검증이다. 이 결과만으로 예측용 또는 학습용 전체 추출을 승인할 근거는 부족하다.

## 실행 환경과 원본

- 원격 프로젝트: `/home/dlckdals/timeseriesproject`
- Parquet/CLI 환경: `ts_env`, Python 3.12.16, PyArrow 25.0.0
- GPU 추론 환경: `miniconda3/envs/tsp`, Python 3.11, PyTorch 2.9.0+cu128, CUDA 12.8, NVIDIA RTX 5070 Ti
- 입력 Picklebot Parquet 3개: test 264,535행, train 2,116,274행, validation 264,534행; 합계 2,645,343행
- 원본에는 `playId`, `game_pk`, `pitcher_mlbam_id` 열이 없고 `game_date`라는 열 대신 날짜 열 `date`가 있다. `date`는 전체 원본에서 결측 0건, 투수 이름은 채워져 있다. `video_link` URL의 `playId`는 200/200에서 파싱됐지만, 경기 ID와 MLBAM 투수 ID는 StatsAPI 연결 전까지 알 수 없었다.
- 원본 3개 Parquet SHA-256을 작업 후 재확인했으며 이전 기록과 일치한다.

| 원본 파일 | SHA-256 |
|---|---|
| `test_c9d5c4cc29508351_0000.parquet` | `4bc93aa8c5a1769022256bc7f241356688998af6d149c2666f921c9d71bfde99` |
| `train_c9d5c4cc29508351_0000.parquet` | `f7d2ae4a7fb23bf960f56f7385c01ab82b3e3b743531cc66562134ca9f3c8579` |
| `validation_c9d5c4cc29508351_0000.parquet` | `ab827eb70365a95f2414d7958aada6b4cef6908c154992619eea1335913d54e0` |

## 표본과 실제 수집

전체 3개 원본 shard를 합쳐 `stratified` 샘플링을 했고 seed는 `2026`, 표본은 200개다. 샘플은 2016–2023 시즌, 우완 113/좌완 87, MLBAM 투수 157명, 확인된 구종 16종을 포함한다. 구종 미상은 13개다. Picklebot 영상이 존재하는 투구에서 뽑은 표본이므로 MLB 전체 투구의 대표 표본은 아니다.

1. MLB StatsAPI schedule 184개 날짜 응답과 Play-by-Play 2,539개 경기 피드를 가져왔다. 실패는 각각 0건이다. PBP 응답에서 총 748,675개 투구 레코드를 인덱싱했다. 표본 200개 전부 고유 `playId` 후보가 하나였고 결과는 `matched_exact=200`, `unmatched=0`, `ambiguous=0`이다.
2. `atBatIndex`는 0부터 시작하고 Statcast `at_bat_number`는 1부터 시작한다. 200/200 모두 `at_bat_number = statsapi_at_bat_index + 1`이며 `verified_zero_based_sequence`로 기록됐다.
3. 복원한 195개 고유 `game_pk`에 대해 Baseball Savant CSV 195개를 받았다. CSV 총 59,342행, 실패 0건이다. CSV에는 `playId`가 없어 UUID 직접 조인은 불가능하다. 대신 `game_pk + at_bat_number + pitcher + pitch_number`로 StatsAPI 복원 정보와 대조했다. 결과는 `matched_crosschecked=200`, unmatched 0, ambiguous 0이다. 따라서 Statcast의 직접 `playId` exact-match 비율은 0%지만 검증된 교차 조인은 200/200 (100%)이다.

데이터 출처: [MLB StatsAPI Play-by-Play](https://statsapi.mlb.com/api/v1.1/game/{gamePk}/feed/live), [Baseball Savant Statcast CSV 문서](https://baseballsavant.mlb.com/csv-docs). 실제 CSV 조회는 `https://baseballsavant.mlb.com/statcast_search/csv?all=true&type=details&game_pk=<gamePk>` 형식으로 했다. 원본 응답은 파일럿 `source_snapshots/` 아래 보존했다.

## Zone 및 투구 물리 정보

200개 Statcast 교차 조인 중 Zone과 plate 좌표가 있는 표본은 189개다. 나머지 11개는 원본 응답에 값이 없어 결측으로 유지했다. 임의 보정은 없고 Zone 코드 유효성 오류도 0건이다.

| 원본 Statcast Zone | 행 수 | 원본 Statcast Zone | 행 수 |
|---:|---:|---:|---:|
| 1 | 3 | 8 | 11 |
| 2 | 4 | 9 | 9 |
| 3 | 4 | 11 | 28 |
| 4 | 3 | 12 | 16 |
| 5 | 8 | 13 | 40 |
| 6 | 8 | 14 | 45 |
| 7 | 10 | 결측 | 11 |

13개 코드 1–9 및 11–14가 모두 실제 관측됐다. `plate_x`, `plate_z`, 구속, spin axis, 릴리스 위치 x/y/z, 속도 `v0`, 가속도 `a`, movement `pfx_x/z`는 각각 189/200개에서 확보됐다. 회전수는 182/200, arm angle은 93/200이다. spin direction 필드는 0/200으로, 해당 표본에서는 미제공이다.

## 실제 영상 2개 Pose smoke

원격 GPU에서 카탈로그가 선택한 영상 2개에 대해 MP4 preflight, 다운로드, 디코딩, 기존 RT-DETR + ViTPose 추론을 완료했다. 두 MP4 모두 preflight 접근 가능했고, 각각 196프레임과 202프레임을 디코딩했다. 두 영상은 1280×720, 29.97003 FPS다. COCO-17 Raw NPZ와 검출 산출물 모두 저장됐다.

| 지표 | 결과 |
|---|---:|
| Raw NPZ 생성 및 읽기 가능 | 2/2 |
| QC `measured` | 2/2 |
| QC `pass / review / reject / unknown` | 0 / 2 / 0 / 0 |
| QC 사유 `camera_view_unknown` | 2 |
| QC 사유 `tracking_id_switch_risk_unknown` | 2 |
| 측정 실패 | 0 |
| 수동 릴리스 이벤트 확인 / temporal validation | 0/2 / 0/2 |

미확인 카메라/트래킹 상태를 pose 측정 실패와 합산하지 않았다. 두 클립은 탐색 분석에는 남기지만, QC pass가 필요한 학습 표본 수는 0이다.

## 준비도와 카탈로그 검증

| 단계 또는 검사 | 결과 |
|---|---:|
| `raw_ready` | 2/200 (1%) |
| `analysis_ready` | 2/200 (1%) |
| `zone_analysis_ready` | 189/200 (94.5%) |
| `pre_release_ready` | 0/200 |
| Zone 학습 가능 표본 (`usable_for_zone_training`) | 0 |
| `schema_validity` / `validation_status` | `valid` / `partial` |

최종 catalog 행 수는 pitches 200, video assets 200, labels 200, pitch physics 200, joins 400, venues 0, review queue 0이다. joins 400행은 pitch별 StatsAPI 1행과 Statcast 1행을 뜻한다. `(pitch_uid, source_dataset)` 중복은 0건이다. 데이터 품질 리포트에서 중복 pitch UID, 중복 game/play ID, 중복 video asset, pitch당 복수 영상, Zone 매핑 오류, 외래 키 오류가 모두 0건이었다. `schema_validity=valid`는 파일 구조/키 검증 결과이고, `validation_status=partial`은 연구 준비도가 아직 일부 단계에만 도달했음을 뜻한다.

## CURRENT 포인터, 재실행 및 dry-run

StatsAPI와 Statcast enrichment를 각각 같은 입력으로 다시 실행했다. 두 번째 실행 후에도 pitches 200, video assets 200, labels 200, physics 200, joins 400이 유지됐고 pitch/source 중복은 0이었다. `catalog_versions/CURRENT.json`은 `20261031T013710510319Z-2591961b`를 가리킨다. 실제 reader `resolve_catalog_read_path()`는 해당 immutable generation의 Parquet을 열었고, 200행이 canonical compatibility 경로와 일치했다. `validate`는 `valid=true`를 반환했다.

마지막 `extract --dry-run`은 카탈로그의 pitch 200개와 video asset 200개를 선택했고, 고아·영상 없음·잘못된 URL은 각각 0개였다. `gpu_inference=not_started`였다. 대규모 추론은 실행하지 않았다.

주요 CLI 명령:

    cd /home/dlckdals/timeseriesproject
    export PYTHONPATH=$PWD

    # 실제 원본 Parquet 3개에서 계층 표본 생성
    ./ts_env/bin/python -m timeseriesdataset.v2 pilot --source timeseriesdataset/output/GerritCole/metadata/picklebot2m_metadata_cache/test_c9d5c4cc29508351_0000.parquet --source timeseriesdataset/output/GerritCole/metadata/picklebot2m_metadata_cache/train_c9d5c4cc29508351_0000.parquet --source timeseriesdataset/output/GerritCole/metadata/picklebot2m_metadata_cache/validation_c9d5c4cc29508351_0000.parquet --output timeseriesdataset/output/mlb_pitch_dataset_v2_pilot --sample-limit 200 --seed 2026 --sampling-strategy stratified --batch-size 20000

    # 완료된 StatsAPI 원본 스냅샷으로 exact playId 복원
    ./ts_env/bin/python -m timeseriesdataset.v2 enrich --dataset-root timeseriesdataset/output/mlb_pitch_dataset_v2_pilot --cache-only

    # 보존된 실제 Baseball Savant CSV를 오프라인 import
    ./ts_env/bin/python -m timeseriesdataset.v2 enrich --dataset-root timeseriesdataset/output/mlb_pitch_dataset_v2_pilot --offline --statcast-csv timeseriesdataset/output/mlb_pitch_dataset_v2_pilot/source_snapshots/statcast/statcast_games_combined.csv

    ./ts_env/bin/python -m timeseriesdataset.v2 validate --dataset-root timeseriesdataset/output/mlb_pitch_dataset_v2_pilot
    ./ts_env/bin/python -m timeseriesdataset.v2 report --dataset-root timeseriesdataset/output/mlb_pitch_dataset_v2_pilot --output timeseriesdataset/output/mlb_pitch_dataset_v2_pilot/remote_actual_pilot_report.json
    ./ts_env/bin/python -m timeseriesdataset.v2 extract --dataset-root timeseriesdataset/output/mlb_pitch_dataset_v2_pilot --dry-run

    # 원격 CUDA 환경에서만 수행한 2개 영상 smoke
    /home/dlckdals/miniconda3/envs/tsp/bin/python -m timeseriesdataset.v2 extract --dataset-root timeseriesdataset/output/mlb_pitch_dataset_v2_pilot --sample-limit 2 --seed 2026 --preflight

StatsAPI 일정/PBP와 Statcast 파일은 각각 bounded-concurrency 일회성 원격 fetch runner로 수집했다(StatsAPI 8 workers, Savant 4 workers). 수집 원본과 요약 JSON은 pilot source_snapshots 폴더에 저장했지만 fetch runner 자체는 저장소에 추가하지 않았다. 이후 enrichment, validation, report, dry-run 명령은 위 CLI로 재실행 가능하다.

코드 회귀 검증은 이 실행에 앞서 원격 Python 3.12 환경에서 `pytest -q timeseriesdataset/tests` 73 passed, 0 failed, 0 skipped였으며 2개의 기존 pandas 경고가 있었다. 이번 파일럿에서는 별도 pytest를 다시 실행하지 않고 실제 Parquet `validate`, 실제 리포트, 반복 enrichment, 2개 영상 GPU smoke를 실행했다.

## 저장 경로와 정리 내역

- 파일럿 카탈로그와 실제 최종 리포트: `/home/dlckdals/timeseriesproject/timeseriesdataset/output/mlb_pitch_dataset_v2_pilot/remote_actual_pilot_report.json`
- StatsAPI fetch 요약: 파일럿 루트의 `pilot_statsapi_prefetch_summary.json`
- Statcast 원본: 파일럿의 `source_snapshots/statcast/game_<game_pk>.csv`, `statcast_games_combined.csv`, `fetch_summary.json`
- 사용자가 12GB 백업했다고 승인한 기존 archive `/home/dlckdals/timeseriesproject/timeseriesdataset/output/GerritCole/GerritCole.zip`(12,237,662,062 bytes)만 삭제했다. 그 디렉터리에 남은 다른 결과물과 원본 Parquet은 보존했다. 세 원본 Parquet SHA-256은 위와 같이 삭제 후 다시 검증했다.

