# MLB Pitch Dataset v2

[English](README.md) | [한국어](README_KR.md)

범용 MLB 투구 분석을 위한 수집·조인·검증 도구입니다. 원본 동영상 포즈 추출 결과는 유지하고, 투구별 metadata와 Statcast/MLB StatsAPI 라벨을 별도 카탈로그로 연결합니다.

## 보장하는 데이터 원칙

- 기본 필터는 전체 선수·손·구종·시즌입니다. Gerrit Cole FF/SI 선택은 명시적 legacy preset입니다.
- `zone_statcast_raw`는 원본 13개 구역 `1–9, 11–14`를 그대로 유지합니다. `10`, 누락, 범위 밖 값은 다른 구역으로 바꾸지 않습니다.
- 라벨, 사전 정보, 사후 투구 물리는 파일과 시점으로 구분합니다. `plate_x/z`는 실제 홈플레이트 통과 위치이며 투수의 의도한 목표가 아닙니다.
- 기존 raw NPZ, COCO-17 keypoints, PTS/time_base 및 탐지 추적을 덮어쓰지 않습니다. legacy backfill은 파일을 읽고 해시·링크만 기록합니다.
- Metadata 수집과 pilot은 모델을 시작하지 않습니다. 영상 추출은 `extract` 명령을 실행할 때만 시작합니다.

## 시작하기

### Python 3.12 환경

PyArrow 카탈로그 입출력과 검증 라이브러리를 프로젝트 내부 Conda 환경에 설치합니다.

```bash
conda env create --prefix ./ts_env --file environment.yml
conda activate ./ts_env
python --version  # Python 3.12.x
python -c 'import pyarrow; print(pyarrow.__version__)'
```

`ts_env/`는 생성된 가상환경으로 `.gitignore`에 포함됩니다. CPU/플랫폼별 영상 추론 의존성과 RT-DETR·ViTPose checkpoint는 별도이며, 이 환경 설치는 전체 추론을 시작하지 않습니다.

`data_extraction/` 폴더에서 도움말과 설정 확인:

```bash
python -m timeseriesdataset.v2 --help
python -m timeseriesdataset.v2 metadata --dry-run
python -m timeseriesdataset.v2 pilot --sample-limit 100 --seed 2026 --dry-run
python -m timeseriesdataset.v2 extract --pitcher-ids 543037 --hands R,L --dry-run
```

Parquet catalog 입출력에는 `pyarrow`가 필요합니다. Metadata 입력은 로컬 Parquet shard 또는 Hugging Face Picklebot-2M downloader를 사용합니다. 로컬 파일로 오프라인 ingest:

```bash
python -m timeseriesdataset.v2 metadata \
  --source /data/picklebot/shard-000.parquet \
  --output /data/mlb_pitch_dataset_v2 \
  --pitcher-ids 543037,605280 \
  --hands R,L --pitch-types FF,SI,SL,CH --seasons 2024,2025
```

필터 인자를 생략하면 전체 값이 선택됩니다. 실제 100개 metadata pilot은 GPU를 사용하지 않습니다.

```bash
python -m timeseriesdataset.v2 pilot \
  --source /data/picklebot/shard-000.parquet \
  --output /data/mlb_pitch_dataset_v2_pilot \
  --sample-limit 100 --seed 2026
```

Statcast CSV enrichment는 오프라인이며 source CSV를 해시 이름으로 snapshot에 보관합니다. MLB feed는 기본 cache-only이고 `--online`이 있을 때만 네트워크 요청을 보냅니다.

```bash
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 \
  --offline --statcast-csv /data/statcast.csv
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --cache-only
python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --online
python -m timeseriesdataset.v2 validate --dataset-root /data/mlb_pitch_dataset_v2
python -m timeseriesdataset.v2 report --dataset-root /data/mlb_pitch_dataset_v2
```

기존 NPZ를 재추론 없이 연결하려면 manifest CSV의 `pitch_uid` 또는 `play_id`, `video_asset_id` 또는 `video_id`, `keypoint_file` 열을 사용합니다. 식별자가 없으면 파일 hash/path 기반의 검토 가능한 fallback ID를 만듭니다.

```bash
python -m timeseriesdataset.v2 backfill \
  --manifest /data/legacy/manifest.csv --raw-root /data/legacy \
  --dataset-root /data/mlb_pitch_dataset_v2
```

전체 영상 재추출은 별도 명령입니다. `extract`는 기본 dry-run이 아니므로, 실행하면 선택된 영상에 RT-DETR/ViTPose pipeline을 실행합니다. `PICKLEBOT_EXTRACTION_MODE=legacy|optimized|shot_first`로 모드를 고를 수 있습니다. 기본값 `optimized`와 `legacy`는 기존 full-video RT-DETR 경로를 유지합니다. 새 opt-in `shot_first`는 CPU scene segmentation과 대표 프레임 제안 후 후보 shot에만 dense RT-DETR을 실행하고, 전체 source frame/PTS와 명시적 detector coverage mask를 보존합니다. 투수 신원과 검증되지 않은 카메라 view는 사람의 확인 전까지 review/unknown으로 남습니다. 실제 20개 영상 shot-first GPU 검증은 아직 수행하지 않았고, 실행 준비 및 미측정 사유는 [shot-first 구현·검증 보고서](docs/shot_first_extraction_mode_2026-10-31.md)에 기록했습니다.

`shot_first`의 선택 영상을 더 좁히려면 `PICKLEBOT_CLIP_SCENE_FILTER=1`을 명시합니다. 순서는 영상 카탈로그 선택 → 저비용 대표 프레임 RT-DETR로 사람 후보 확인 → 후보 shot의 최대 5개 대표 프레임만 로컬 OpenAI CLIP으로 스튜디오/야구장 장면 판정 → 확실한 스튜디오 shot 제외 → 남은 후보에 dense RT-DETR/ViTPose입니다. 사람 후보가 없거나 CLIP 결과가 불충분·혼합이면 자동 제외하지 않고 review/기존 후보 규칙을 따릅니다. CLIP은 장면 맥락만 분류하며 투수 신원이나 실제 투구 동작은 판정하지 않습니다. `.pt` checkpoint는 로컬 경로에서만 읽고 자동 다운로드하지 않습니다. 기존 raw를 보호하려면 별도 출력 root에 catalog를 복사해서 실행하세요.

```bash
mkdir -p /data/mlb_clip_filter_pilot
cp -a /data/mlb_pitch_dataset_v2_pilot/catalog /data/mlb_clip_filter_pilot/
PICKLEBOT_EXTRACTION_MODE=shot_first \
PICKLEBOT_CLIP_SCENE_FILTER=1 \
PICKLEBOT_CLIP_CHECKPOINT="$HOME/.cache/clip/ViT-B-32.pt" \
PICKLEBOT_VIDEO_CACHE_DIR=/data/mlb_pitch_dataset_v2_pilot/video_cache \
PICKLEBOT_KEEP_VIDEO_CACHE=1 PICKLEBOT_REQUIRE_CACHED_VIDEO=1 \
python -m timeseriesdataset.v2 extract \
  --dataset-root /data/mlb_clip_filter_pilot \
  --pitcher-ids 664141,500779,571656 --seed 2026
```

이 3개 영상의 기존 샘플에 적용한 결과와 판정 한계는 [CLIP 장면 필터 파일럿](docs/clip_scene_filter_pilot_2026-10-31.md)에 정리했습니다. 해당 보고서는 기존 raw NPZ를 수정하지 않은 사후 검증이며, 새 raw 결과를 만들려면 CUDA 호스트에서 위처럼 격리된 출력 경로로 추출해야 합니다.

## Dataset layout

### 게임 ID 복구와 오프라인 Statcast CSV 순서

game_pk가 없는 catalog pitch에 play_id가 있으면 먼저 StatsAPI PBP를 cache-only 또는 명시적 online 모드로 보강합니다. cache-only는 dataset의 모든 저장된 PBP 후보 feed를 읽습니다. online은 catalog에서 실제 관측한 game_date가 있는 미해결 play_id에 대해서만 schedule과 해당 날짜의 PBP feed를 요청합니다. schedule 조회 날짜는 라벨 증거가 아니며, 유일한 PBP playId 및 관측된 선수·날짜·타석·투구번호가 일치해야 game_pk를 복원합니다. 복수 후보나 충돌은 review queue로 갑니다.

Statcast CSV는 ID 복구를 먼저 실행한 뒤 import해야 합니다. cache가 충분한 경우 다음 순서로 실행합니다.

python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --cache-only

python -m timeseriesdataset.v2 enrich --dataset-root /data/mlb_pitch_dataset_v2 --offline --statcast-csv /data/statcast.csv

저장된 후보 feed가 부족하고 외부 요청이 허용된 경우 첫 명령에만 --online을 지정합니다. 이 요청은 전체 영상 추출이나 GPU 추론을 시작하지 않습니다.

```text
dataset/
├── source_snapshots/{picklebot,statcast,mlb_feed}/
├── catalog/{pitches,video_assets,venues,labels,pitch_physics,joins}.parquet
├── catalog_versions/{CURRENT.json,<generation>/}
├── raw/{keypoints,detections}/
├── derived/{events,pose2d,pose3d,ball3d}/
├── qc/review_queue.parquet
├── configs/{schema_version,extraction_config}.json
└── validation_report.json
```

상세 필드와 원천별 의미는 [데이터 계약](docs/mlb_pitch_dataset_v2_data_contract.md), [필드 사전](docs/field_dictionary.md), [추출 흐름](docs/dataset_extraction_overview.md)을 참조하세요. 영상 병렬화 구현 및 실제 파일럿 기준선/미측정 항목은 [영상 추출 파이프라인 검증 보고서](docs/video_extraction_pipeline_optimization_2026-10-31.md)에 있습니다. v1 raw 파일을 연결하는 방법은 [마이그레이션 안내](docs/migration_v1_to_v2.md)에 있습니다.

`catalog_versions/CURRENT.json`은 마지막으로 커밋한 Parquet 세트를 가리킵니다. Metadata/enrichment/backfill은 검증된 새 세트를 먼저 만들고, 기존 파일은 버전 폴더에 보존합니다. 파일 교체 중 오류가 나면 직전 세트를 복원하고, 중단 후 다음 v2 catalog read/`validate`에서도 journal을 확인해 복구합니다.

`report`는 스키마 검증과 연구 준비도를 분리합니다. `schema_validity.status`는 Parquet 구조·키·외래 키 검사이고, `research_readiness.stages`는 `raw_ready`, `analysis_ready`, `zone_analysis_ready`, `pre_release_ready`별 표본 수입니다. Pose-only 자료는 유효한 프레임 시계열과 측정 pose가 있으면 일반 시간 분석에 남길 수 있습니다. Pre-release 예측 표본에는 별도로 QC pass, 확인된 release event, 시간 누수 검사가 필요합니다. 구형 `validation_status`는 연구 준비도 상태(`ready`/`partial`/`not_ready`)로만 사용합니다.

## 해석상 주의점

Picklebot-2M의 영상 선택 및 Ball/Called Strike 구성이 전체 MLB 투구의 대표 표본을 보장하지 않습니다. 투구 유형과 시즌 분포가 함께 변할 수 있으므로 선수·경기·시즌 단위 분할과 구종-연도 교란 점검이 필요합니다. 카메라 시점, 미러 여부, 이벤트 프레임, 3D 좌표계는 근거가 없으면 `unknown`/`not_run`으로 둡니다.

Statcast의 2025년까지 plate 위치는 홈플레이트 앞쪽 기준, 2026년부터 가운데 기준입니다. `plate_crossing_reference`에 이 차이를 기록합니다. 공식 필드 안내는 [Baseball Savant CSV documentation](https://baseballsavant.mlb.com/csv-docs), MLB play-by-play 예시는 [MLB StatsAPI](https://statsapi.mlb.com/api/v1/game/716390/playByPlay)에서 확인할 수 있습니다.

## 개발 검증

```bash
./ts_env/bin/python -m compileall -q timeseriesdataset
./ts_env/bin/python -m pytest -q timeseriesdataset/tests
```

PyArrow 실파일 전체 경로 테스트는 합성 Picklebot Parquet 및 Statcast CSV를 만들고 metadata → StatsAPI enrichment → Statcast enrichment → 반복 실행 → validate/FK → report → `extract --dry-run` 순서로 실행합니다.

```bash
./ts_env/bin/python -m pytest -s -q timeseriesdataset/tests/test_v2_pyarrow_cli_integration.py
```

## RQ3 modeling

RQ3 modeling uses the fixed Gerrit Cole FF 2022–2023 `game_pk` split and keeps the 13 Statcast raw zones distinct. The shared loader, leakage checks, models, metrics, commands, and RQ2 handoff settings are documented in [the RQ3 pipeline README](../fml/analysis/rq3_modeling/fml_initial/modeling/rq3/README.md). The visualization notebook is `modeling/rq3/rq3_modeling_visualization.ipynb`.
