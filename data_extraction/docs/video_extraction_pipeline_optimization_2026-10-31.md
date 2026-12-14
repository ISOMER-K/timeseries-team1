# MLB 영상 추출 파이프라인 최적화 검증 — 2026-10-31

## 요약

RT-DETR/ViTPose 모델과 기존 raw 산출물 계약을 유지하면서 다운로드 완료 순서 처리와 영상 간 CPU 선행 디코딩을 추가했다. GPU 추론은 기존처럼 한 프로세스의 단일 실행 스레드가 소유한다. 새 기본 경로는 다음 영상 하나를 미리 열고 최대 두 프레임을 준비해 현재 영상의 추론과 겹친다.

성능 개선은 아직 주장할 수 없다. 기준선은 실제 MLB 영상 2개에서 13.288초였지만, 원격 결과 폴더에 입력 MP4가 하나도 남아 있지 않아 같은 영상을 새 경로로 재실행할 수 없었다. 당시 기준선은 RT-DETR 및 ViTPose의 모든 source frame을 처리했다. 현재도 기존 detection trace 계약을 지키기 위해 RT-DETR을 영상 전체에서 실행한다.

## 코드 변경

- `prefetch_downloads()`는 작업 완료 순서대로 결과를 내보내 앞서 요청한 느린 다운로드가 뒤의 완료된 영상을 막지 않게 한다. 다운로드 동시성은 기본 4개이며 `PICKLEBOT_DOWNLOAD_WORKERS`와 `PICKLEBOT_DOWNLOAD_AHEAD`로 제한할 수 있다.
- 후보 행은 `video_id` 기준으로 먼저 확인한다. 완전히 같은 행은 한 번만 처리하고, 서로 다른 pitch/video identity가 같은 ID를 공유하면 추론하지 않고 manifest에 `needs_review`를 남긴다.
- `optimized` 모드는 다음 영상 하나를 CPU producer에서 미리 열고, 2개 프레임 한도의 queue에서 decode, BGR→RGB 변환, histogram 준비를 한다. 현재 영상의 RT-DETR/ViTPose와 manifest 저장은 단일 소비자 스레드가 수행한다. 큐가 차면 producer가 대기하므로 프레임을 영상 전체만큼 메모리에 쌓지 않는다.
- `legacy` 모드는 다음 영상 CPU 준비를 끄고 과거처럼 한 영상씩 RGB/histogram 준비와 추론을 수행한다. `PICKLEBOT_EXTRACTION_MODE=legacy|optimized`로 선택하고, 기본값은 `optimized`다.
- 새 profiler 항목은 `detector_cpu_prepare`, `detector_packet_queue_wait`, `pitching_shot_selection`이며 source/detector/pose 프레임 수를 counter에 남긴다. 기존 detection, pose, download, QC, NPZ 저장 타이머도 유지한다. stage 시간은 CPU와 GPU 작업이 겹칠 수 있으므로 합계를 전체 wall time으로 해석하면 안 된다.
- `PICKLEBOT_KEEP_VIDEO_CACHE=1`은 완료 후 MP4와 provenance sidecar를 보존한다. `PICKLEBOT_VIDEO_CACHE_DIR`로 캐시 경로를 지정할 수 있다. `PICKLEBOT_REQUIRE_CACHED_VIDEO=1`은 캐시에 없거나 SHA-256 provenance 확인에 실패한 MP4에 네트워크 요청을 하지 않고 실패시키며, video link preflight도 건너뛴다.

보존한 계약은 다음과 같다.

- RT-DETR full-video detection trace와 모든 연속 source frame 유지 (`FRAME_STEP=1`)
- FPS, 원본 PTS/time base, 해상도, COCO-17 원 좌표 및 confidence 유지
- 기존 NPZ/checkpoint 재사용, fingerprint 검증, 실패 영상별 복구, atomic manifest 갱신 유지
- 모델은 한 프로세스에서 한 번만 로드하고 GPU 추론은 동시에 한 곳에서만 실행
- 카메라 시점과 tracking risk는 근거가 있는 수동 라벨이 없으면 `unknown` 유지

## 실행 검증

### 자동 테스트

Python 3.12 프로젝트 `ts_env`에서 실행:

```bash
./ts_env/bin/python -m pytest -q timeseriesdataset/tests
./ts_env/bin/python -m compileall -q timeseriesdataset
```

- 테스트: **85 passed, 1 skipped**
- 컴파일: 통과
- skip은 로컬 `ts_env`에 PyAV/OpenCV가 없어 합성 MP4 테스트를 로컬에서 열 수 없어서 발생했다. 다른 모든 테스트에는 PyArrow 실파일 통합 경로가 포함됐으며 skip되지 않았다.
- 같은 합성 MP4 테스트를 Tailscale 원격 GPU 환경의 기존 PyAV/OpenCV로 별도 실행했다. 실제 MP4 encode/decode, 원본 PTS 단조성, 알려진 장면 전환 frame 9, 연속 구간 `(0–8, 9–17)` 검증이 **통과**했다. 테스트 입력은 18프레임 합성 영상이며 RT-DETR/ViTPose 모델은 로드하지 않았다.
- `git diff --check`는 작업 폴더가 Git 저장소가 아니어서 실행할 수 없다. 수정 파일 trailing whitespace 검사는 통과했다.

### 실제 MLB 기준선

원격 파일럿의 기존 `configs/active_run.json` profiler를 읽었다. 영상은 2개, 총 398 source frame (196/202), 1280×720, 29.97003 FPS다. 이 값은 변경 전 실행의 기준선이며 신규/기존 경로를 같은 조건에서 반복 비교한 benchmark가 아니다.

| 기준선 항목 | 실측 |
|---|---:|
| profiler wall time | 13.288초 |
| 처리량 | 9.03 영상/분 |
| end-to-end source throughput | 약 29.95 frame/초 |
| 다운로드 stage 누계 | 0.730초 |
| RT-DETR preprocess / forward / postprocess | 1.737 / 5.278 / 0.244초 |
| ViTPose preprocess / forward / postprocess | 0.274 / 0.294 / 0.508초 |
| RT-DETR frame 수 | 398 |
| ViTPose 입력 frame 수 | 398 |
| raw NPZ validate/save | 0.012초 |

| 실행 경로 | wall time | 처리량 | RT-DETR frame 감소 | 상태 |
|---|---:|---:|---:|---|
| 기존 경로 (`legacy`, 기존 실제 2개 영상) | 13.288초 | 9.03 영상/분 | 0% (398/398 처리) | 기존 profiler 로그에서 읽음 |
| 새 경로 (`optimized`, 같은 실제 영상) | 미측정 | 미측정 | 0% 감소, 전체 source frame trace 유지 | 재실행할 MP4 없음 |

stage 누계에는 비동기 작업이 겹칠 수 있고 이전 profiler가 decode wait, RGB/histogram, camera/shot analysis, manifest 쓰기, GPU utilization, peak VRAM 및 CPU/RAM peak를 따로 계측하지 않았다. 따라서 기존 stage 값만으로 CPU 병목이나 GPU 점유율을 추정하지 않았다.

이번 작업에서 원격 `.../timeseriesdataset/output` 아래 MP4를 검색했으나 남아 있는 파일이 없었다. 기존 `process_one_clip()`이 `KEEP_RAW_VIDEOS=False`일 때 MP4와 sidecar를 제거했기 때문이다. 새로운 실제 RT-DETR/ViTPose run, baseline 대 optimized 처리량 비교, GPU utilization/VRAM 계측은 실행하지 않았다. 원격 원본 raw NPZ/checkpoint/catalog에는 쓰지 않았고, 합성 테스트 파일은 `/tmp`에서만 사용했다.

### 실데이터 품질 근거

기존 2개 영상에서 pose 측정은 2/2였지만 QC는 `pass=0`, `review=2`, `reject=0`이었다. 두 샘플 모두 `camera_view=unknown`, `tracking_id_switch_risk=unknown`이며, 수동 cut/투수 GT가 없어 cut precision/recall, pitcher selection accuracy, ID switch rate는 미측정이다. 영상 시점별 분포는 `unknown=2`다.

합성 테스트는 알려진 단색 cut을 찾아내고 source frame/PTS 및 연속 구간이 유지되는지만 확인했다. MLB 영상의 실제 cut/selection 정답을 검증한 것으로 해석하면 안 된다.

## 아직 하지 않은 최적화

- RT-DETR sparse frame sampling 또는 생략: 성공 산출물에는 전체 영상의 연속 detection trace가 필요하다. 프레임을 건너뛰거나 빈 detection으로 채우면 기존 raw/detection 계약을 위반하므로 활성화하지 않았다. 현재 RT-DETR GPU 프레임 감소량은 **0%**다.
- 5–10fps adaptive shot boundary 단계와 cut 주변 원본 경계 재탐색: 합성 cut 회귀는 있지만 실제 MLB cut GT benchmark가 없어서 기본 추출기에서 사용하지 않았다.
- 여러 영상의 RT-DETR/ViTPose GPU batch 결합, 별도 결과 저장 worker, GPU/RAM utilization sampler: 구현하지 않았다. 현재는 한 GPU owner와 직렬 manifest/atomic artifact 저장을 유지한다.
- 자동 camera view 분류: 시점 ground truth가 없고 데이터 계약상 근거 없는 view inference를 하지 않는다. 미확정 값은 `unknown`이다.

## 판단 및 다음 파일럿

**전체 데이터 추출은 아직 NO-GO다.** 최적화 경로의 실제 MLB 처리량 비교가 없고 기존 실영상 2개가 모두 QC review였으며, 다양한 선수·투구 손·구종·카메라 시점으로 10–20개 표본을 검증하지 않았다. 먼저 provenance가 확인된 기존 MP4 캐시를 준비한 다음 `legacy`와 `optimized`를 별도 output root에서 같은 10–20개 샘플에 대해 3회 이상 교차 실행하고, 처리량과 원본 frame/PTS/detection trace/선택 구간/pose/QC를 비교해야 한다.

캐시만 사용하고 네트워크 요청을 막는 파일럿 명령 예시:

```bash
export PICKLEBOT_REQUIRE_CACHED_VIDEO=1
export PICKLEBOT_KEEP_VIDEO_CACHE=1
export PICKLEBOT_VIDEO_CACHE_DIR=/path/to/verified/video_cache
export PICKLEBOT_DOWNLOAD_WORKERS=4
export PICKLEBOT_DOWNLOAD_AHEAD=4

# 각 output root에는 같은 catalog/pitches.parquet 및 catalog/video_assets.parquet을 둔다.
PICKLEBOT_EXTRACTION_MODE=legacy \
  ./ts_env/bin/python -m timeseriesdataset.v2 extract \
  --dataset-root /path/to/bench/baseline --sample-limit 20 --seed 2026

PICKLEBOT_EXTRACTION_MODE=optimized \
  ./ts_env/bin/python -m timeseriesdataset.v2 extract \
  --dataset-root /path/to/bench/optimized --sample-limit 20 --seed 2026
```

`PICKLEBOT_REQUIRE_CACHED_VIDEO=1`은 missing cache에서 다운로드를 시도하지 않는다. 원격 확인 시 현재 파일럿 MP4 캐시는 비어 있으므로 위 명령은 실제 검증 캐시를 별도 제공한 뒤에만 실행할 수 있다. 신규 다운로드, 20개 이상 추출, 전체 GPU 작업은 이번 작업에서 실행하지 않았다.
