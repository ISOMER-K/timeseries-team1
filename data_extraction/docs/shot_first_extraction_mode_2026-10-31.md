# `shot_first` 2D pose 추출 모드 — 구현 및 검증

## 범위와 현 코드 감사

이번 변경은 2D COCO-17 pose 추출에 한정한다. 3D 재구성, 2D→3D lifting, SMPL, 3D candidate/viewer는 구현하지 않았다.

기존 추출 경로를 읽은 결과:

- 영상은 `download_video()`에서 캐시·provenance를 확인하고 `SourceVideoReader.iter_frames()`가 원본 frame index, PTS, timestamp, time base를 낸다. 새 프레임 간격을 만들지 않는다.
- `make_frame_histogram()`은 64×36 grayscale, 32-bin histogram을 만든다. `scene_change_score()`는 Bhattacharyya 거리, cut threshold는 `0.55`다.
- `legacy`와 `optimized` 모두 첫 pass 전체 프레임에서 RT-DETR을 수행한다. `optimized`의 변경점은 bounded CPU decode/preparation과 다음 영상 lookahead이며, detector 호출 수를 줄이지 않는다.
- `pitcher_anchor()`는 기존 모드에서 발 위치의 고정 ROI `(x=.05–.65, y=.62–1.0)` 밖 인물을 후보에서 제외한다. `build_pitcher_segments()`는 탐지 confidence, PTS 기반 지속 시간, box 연속성을 사용하고 여러 eligible segment가 있으면 review를 요구한다.
- `classify_camera_view()`에는 검증된 자동 classifier가 없어 수동 override 외에는 `unknown`을 반환한다. 기존 `pose_qc_manifest_fields()`는 tracking switch 검증이 없어 이를 `unknown`으로 남긴다.
- 기존 ViTPose pass는 선택된 연속 pitcher-visible 구간의 모든 source frame을 PTS 확인과 함께 다시 읽는다. `release frame` 검출은 하지 않는다.

## 구현된 동작

`PICKLEBOT_EXTRACTION_MODE=shot_first`를 새 opt-in 모드로 추가했다. 기본값은 계속 `optimized`다. 기존 `legacy`/`optimized`의 segment 선택과 detector 경로는 바꾸지 않았다. 추출 fingerprint에 새 mode/version/샘플링 설정을 넣어 shot-first 결과가 기존 checkpoint와 섞이지 않게 했다.

새 경로는 다음처럼 동작한다.

1. 첫 CPU pass에서 모든 source frame의 histogram/cut/PTS를 기록하고 프레임을 빼지 않는다. 약 5Hz의 저해상도 proposal frame과 cut 경계 양쪽 프레임을 보관한다. shot metadata에는 `shot_id`, inclusive `start_frame/end_frame`, `start_pts/end_pts`, 짧은 장면 및 경계 불확실 상태가 들어간다.
2. 장면 시작·중간·끝의 대표 프레임에 RT-DETR을 적용한다. 표본이 비거나 인원 수가 변하거나 인물이 여러 명이거나 장면이 짧고 경계가 모호하면 추가 대표 프레임을 확인한다. 검출된 인물이 있으면 화면에 한 명만 보여도 후보 장면으로 둔다.
3. 후보 장면의 **모든 연속 프레임**에서 RT-DETR을 수행한다. 선택되지 않은 장면의 프레임도 원본 timeline에는 남기고, `detector_coverage_mask=false`로 탐지를 하지 않은 사실을 표현한다. 후보 장면을 sparse RT-DETR 결과로 오인하지 않도록 coverage를 별도 저장한다.
4. 마운드 ROI는 약한 순위 단서로만 사용하며 shot-first에서는 ROI 밖이라는 이유만으로 사람을 제외하지 않는다. bbox 위치·크기·confidence를 합친 anchor와 box 연속성으로 임시 track을 만든다. RT-DETR `person` 클래스와 box geometry만으로 투수 신원을 증명할 수 없으므로 수동 person override가 없으면 `pitcher_identity_review_required=true`로 둔다. 여러 유사 track의 연결 비용 차이가 `0.05` 미만인 프레임은 switch risk `high` 및 frame 목록으로 남긴다. 검증되지 않은 안정 추적은 `low`라고 주장하지 않고 `unknown`으로 유지한다.
5. 카메라 view는 `camera_view_source=manual`인 검토 라벨만 확정값으로 사용한다. 큰 person box는 close-up 후보를 시사할 수 있지만 crop/zoom 여부가 확인되지 않으므로 `camera_view=unknown`과 근거 사유를 남긴다. center-field/home-plate/side를 person bbox만으로 추정하지 않는다.
6. 샷 내부 bbox 연결에 유사한 후보가 둘 이상 있어 최선·차선 연결 비용 차가 `0.05` 미만이면 그 프레임의 선택 bbox와 provisional track ID를 비우고 `tracking_status_by_frame=ambiguous_person_match`로 저장한다. validator도 ambiguous 프레임에 선택된 인물이나 ID가 들어가면 거부한다. ID는 shot 단위 provisional ID이며 실제 투수 신원 확인을 뜻하지 않는다.
7. 기존 선택 segment 안의 모든 원본 프레임에 ViTPose COCO-17을 수행하고, 기존 raw keypoints, confidence, frame index, PTS, timestamp, FPS, bbox 저장을 유지한다. raw NPZ의 필수 `raw_pose_v2` schema는 그대로다.

QC v2는 원본 배열을 바꾸지 않고 실제 `timestamps_sec`를 이용해 confidence가 유효한 COCO-17 신체 관절의 프레임 간 속도를 body-length 단위로 계산한다. `60 body lengths/sec`와 중앙값+`8 × 1.4826 × MAD` 중 큰 값을 review 기준으로 사용한다. 뼈 길이는 각 연결의 표본 중앙값 대비 `0.45` 미만 또는 `2.2` 초과를 review 증거로 기록한다. 장면 cut과 `frame_valid_mask=false` 프레임은 해당 temporal 측정에서 제외한다. 이 신호는 `review`만 추가하며 단독 자동 reject 기준이 아니다. 매니페스트에는 이상 프레임 번호와 임계값/최댓값을 저장하고, 추출 실패 행도 `pose-qc-v2` 및 신규 지표 열을 일관되게 기록한다.

Detection sidecar는 shot-first에서 `trace_scope=shot_selected_shots`를 쓴다. `frame_indices`, PTS, timestamps는 전체 원본 timeline을 포함하지만 RT-DETR은 `detector_coverage_mask=true`인 후보 장면에만 있다. `full_video_detection_total=-1`로 전체 탐지를 했다고 표시하지 않고 `selected_shot_detection_total`을 따로 둔다. dense reread의 frame index/PTS와 EOF frame count, RT-DETR batch 결과 개수를 첫 pass와 비교해 하나라도 빠지면 추출을 실패 처리한다. raw/trace pair validator는 선택된 모든 pose frame이 dense detector coverage 안에 있고 PTS/timestamp/box가 일치하는지 검사한다. 이전 `full_video` scope도 계속 읽힌다.

## 검증

Python 3.12 `ts_env`에서 수행:

```bash
./ts_env/bin/python -m pytest -q timeseriesdataset/tests/test_shot_first.py
./ts_env/bin/python -m pytest -q timeseriesdataset/tests
./ts_env/bin/python -m compileall -q timeseriesdataset
```

- shot-first 및 temporal QC 집중 회귀: **23 passed**. 원본 경계/PTS 보존, 짧고 불확실한 장면, 후보 선정, 카메라 `unknown`, sparse coverage, ambiguous person 연결 차단, 실제 timestamps 기반 joint jump/bone geometry review, invalid frame 제외를 synthetic 경로로 확인했다.
- 전체 회귀(현재 Viewer 동기화 회귀 포함): **110 passed, 1 skipped, 0 failed**. 유일한 skip은 `test_synthetic_video_shot_detection.py`에서 PyAV(`av`)가 없어 합성 영상 encode/decode 테스트를 실행할 수 없었던 항목이다. 프로젝트 `ts_env`에 `python -m pip install av`를 시도했지만 sandbox DNS가 `pypi.org`를 해석하지 못해 설치되지 않았다. 테스트 수집 시 reason: `could not import 'av': No module named 'av'`.
- PyArrow CLI 통합 회귀: **2 passed**. 합성 Parquet/CSV를 실제로 쓰고 읽는 metadata→enrich→validate→report→extract dry-run 경로를 별도 실행했다.
- `./ts_env/bin/python -m compileall -q timeseriesdataset`: 성공.
- GPU 또는 실제 MLB detector/pose 실행은 이 테스트에 포함되지 않는다.

## QC Viewer 프레임 동기화 수정

Brubaker `video-55974e701a1a4ba99871461fa57cb486269bbb2c02143a763ffb1d32025355a2`는 Raw Pose가 원본 frame 170 / PTS 2.8772초부터, Quintana `video-1b2269e01ca5be07c5cc10fdbcbade810fea45341d3aa04be190b63b92ba2853`는 frame 238 / PTS 3.9706초부터 시작한다. 기존 Viewer는 `video.currentTime=0`일 때 첫 pose timestamp를 더한 값을 찾는 기준으로 사용했고, 슬라이더 seek도 `selected_pose_time - first_pose_time`으로 계산했다. 그래서 두 영상 모두 원본 앞부분(장면 전환 이전 포함)에 segment 첫 포즈를 덧그리는 재현 가능한 오류가 있었다.

두 영상의 pose frame index는 각각 170–389(220 frames), 238–521(284 frames)로 연속적이며, Raw NPZ의 모든 PTS와 timestamp가 full detection trace의 같은 frame index 값과 정확히 일치한다. 이는 추출 원본 시간축이 아니라 Viewer 매핑에서 발생한 오류임을 확인한다. Viewer 데이터에 full detection trace의 source frame 0 timestamp를 `source_time_origin_sec`로 저장하도록 했다. 동기화는 `source_time_origin_sec + video.currentTime`으로 pose timestamp를 찾고, 슬라이더는 `pose_timestamp - source_time_origin_sec`로 원본 영상을 seek한다. 현재 pose timestamp 범위 밖이거나 origin이 검증되지 않은 경우에는 skeleton과 bbox를 숨겨 pose가 다른 장면 위에 남지 않게 한다. 현재 로컬 Viewer의 20/20 클립에서 원본 frame 0 origin을 trace로 확인하고 Viewer를 다시 만들었다. 이 수정은 Viewer display timing만 바꾸며 Raw NPZ, source PTS/frame index, 원본 영상은 수정하지 않는다.

## 실영상 캐시와 benchmark 상태

현재 프로젝트에는 공식 Baseball Savant 소스의 실제 영상 cache 20개와 이전 pilot 결과가 있다. 그 cache는 좌완/우완 각 10개, 구종 코드 17종(unknown 포함), 시즌 2016–2023을 포함한다. 기존 verified benchmark는 같은 20개 영상에서 `legacy` 3회와 `optimized` 3회를 실행했다. 이전 결과의 중앙값은 각각 192.02초와 186.02초(optimized/legacy 1.032×), source 8,854 frames, RT-DETR 8,854 frames, ViTPose 6,384 frames였다. 이 수치는 **이전 두 mode만의 역사적 기준선**이다. 아래 재현 스크립트는 세 mode를 프로젝트 Python 3.12 `ts_env`에서 모두 다시 실행하므로, 비교 결론에는 새 run들만 사용해야 한다.

이번 로컬 환경은 Python 3.12.16이며 PyArrow는 있으나 `torch`, `torchvision`, `transformers`, `av`, `cv2`가 설치되어 있지 않다. `nvidia-smi`도 사용할 수 없고, 검증된 로컬 cache에는 MP4 20개가 존재한다. 따라서 실제 MP4 decode, RT-DETR/ViTPose, 새 `shot_first` GPU run, 동일 cache 20개 실측 비교, 수작업 ground truth annotation을 실행하지 않았다. 기존 run 결과를 shot-first 결과로 간주하지 않았다. `av` 설치는 PyPI DNS 제한으로 실패했다.

이전 20-video pilot의 QC는 `pass=0, review=20, reject=0`이었다. 사람의 투수 신원·좌우 관절·카메라 컷 검토를 수행하지 않은 상태다. 새 shot-first 기능에도 수작업 판정 결과가 아직 없다.

## GPU host에서 20개 동일 cache를 비교하는 명령

RTX 5070 Ti/WSL2에서 프로젝트가 `/home/dlckdals/timeseriesproject`에 있고, 프로젝트 내부 Python 3.12 `ts_env`에 PyTorch CUDA·OpenCV·PyAV·Transformers와 모델 의존성이 준비되어 있으며, 기존 catalog/cache가 보고서 경로에 있는 것을 전제로 한다. CUDA 사전 확인이 실패하면 benchmark를 시작하지 않는다. 각 run에 같은 두 catalog parquet를 복사하고 별도 output root/log를 만들어 결과를 격리한다. 네트워크 다운로드를 차단하고 기존 cache만 사용한다. 이미 존재하는 run 폴더는 덮어쓰지 않는다.

```bash
set -euo pipefail
PROJECT=/home/dlckdals/timeseriesproject
BASE=/home/dlckdals/timeseriesproject/timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031
PYTHON="$PROJECT/ts_env/bin/python"
cd "$PROJECT"
test -f "$BASE/catalog/pitches.parquet"
test -f "$BASE/catalog/video_assets.parquet"
test -d "$BASE/video_cache"
test -x "$PYTHON"
"$PYTHON" -c 'import sys, torch; assert sys.version_info[:2] == (3, 12), sys.version; assert torch.cuda.is_available(), "CUDA GPU unavailable"; print(sys.version.split()[0], torch.cuda.get_device_name(0))'

for repeat in 1 2 3; do
  for mode in legacy optimized shot_first; do
    RUN="$BASE/benchmarks/shot_first/${mode}_${repeat}"
    test ! -e "$RUN"
    mkdir -p "$RUN/catalog"
    cp "$BASE/catalog/pitches.parquet" "$RUN/catalog/pitches.parquet"
    cp "$BASE/catalog/video_assets.parquet" "$RUN/catalog/video_assets.parquet"
    PICKLEBOT_EXTRACTION_MODE="$mode" \
    PICKLEBOT_VIDEO_CACHE_DIR="$BASE/video_cache" \
    PICKLEBOT_KEEP_VIDEO_CACHE=1 \
    PICKLEBOT_REQUIRE_CACHED_VIDEO=1 \
    PICKLEBOT_FORCE_REPROCESS=1 \
    PICKLEBOT_CUDA_EVENT_PROFILING=1 \
    PICKLEBOT_DETECTOR_REVISION=457857cec8ac28ddede40ecee9eed2beca321af8 \
    PICKLEBOT_VITPOSE_REVISION=a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45 \
    HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
    "$PYTHON" -m timeseriesdataset.v2 extract \
      --dataset-root "$RUN" --sample-limit 20 --seed 2026 2>&1 | tee "$RUN/run.log"
  done
done
```

각 run에서 다운로드, source decode, CPU segment/probe, RT-DETR sample/dense frame 수 및 CUDA 시간, ViTPose frame/CUDA 시간, 총 시간, GPU utilization/peak VRAM, frame/PTS 보존율, QC/review 사유를 수집한다. 비교 가능한 이전 benchmark CSV는 `pilot_benchmark_results.csv`다. 수작업 GT는 투구 시작·끝, 투수 위치/ID, 카메라 view, 선택 오류, ID switch 항목으로 별도 기록해야 한다.

## 판단

**대규모 추출: NO-GO.** CPU synthetic 경로와 validator는 통과했지만, 새 모드의 실제 GPU 정확성·속도·추적은 측정되지 않았고 20개 annotation도 아직 검토되지 않았다. 코드 경로는 파일럿 실행 준비가 되었으나 실제 파일럿 검증 완료로 보지는 않는다. shot-first 20개 GPU benchmark와 수동 검토에서 투수 오선택/PTS 손실 0건 및 투구 장면 recall 기준을 확인한 후 재판정해야 한다.
