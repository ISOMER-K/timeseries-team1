# MLB 2D Pose 품질 90점 이상을 위한 조사 및 검증 기준

작성일: 2026-10-31

## 결론

2D Pose 파이프라인 전체에 통용되는 공식 “90점” 기준은 없다. COCO는 관절 위치를 정답 좌표와 비교하는 AP/OKS를 정의하지만, MLB 투구 장면의 인물 식별, 프레임 동기화, 장면 범위, 재현성까지 합친 단일 점수는 정의하지 않는다. 따라서 이 문서와 `pilot_qc_scorecard.json`의 점수는 **프로젝트가 명시한 근거 준비도 점수**이며, 공개 벤치마크 점수나 모델의 정확도 점수로 읽으면 안 된다.

현재 확인된 파일럿에는 20개 영상이 있고, 사람의 QC 검토는 0/20, 직접 클릭한 COCO-17 기준점은 0개다. 반복 실행의 confidence가 높은 관절 위치는 1px 이내였지만, 이것은 실행 간 **반복성**을 말할 뿐 영상 속 실제 투수의 정답 위치와 맞는지 증명하지 않는다. 따라서 현재 데이터는 90점 주장이나 대규모 추출을 뒷받침하지 않는다.

## 연구 근거

| 근거 | 파이프라인에 주는 기준 |
|---|---|
| [COCO Keypoint Evaluation](https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-eval.htm) | 관절 좌표를 사람의 가시성 표시가 있는 기준점과 비교하고 OKS로 평가한다. 모델 confidence만 높거나 반복 실행 간 차이가 작다는 것만으로 관절 위치 정확도를 입증할 수 없다. |
| [MDN: `requestVideoFrameCallback`](https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback) | 실제 합성 대상으로 제시되는 비디오 프레임과 `metadata.mediaTime`을 제공한다. 디스플레이 refresh 기반 `requestAnimationFrame`보다 QC 영상 프레임 동기화에 적합하다. 브라우저가 엄격한 동기화를 보장하지 않으므로 실제 브라우저 검토는 계속 필요하다. |
| [PyAV Frame API](https://pyav.org/docs/stable/api/frame.html) | 프레임의 `pts`는 presentation time이며 `time_base` 단위와 함께 보존해야 한다. Frame index만으로 PTS를 대체하면 안 된다. |
| [NIST exact binomial intervals](https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm) | 표본이 작거나 실패가 적은 경우 exact binomial confidence limit을 쓸 수 있다. 이 프로젝트 scorecard는 one-sided 95% Clopper–Pearson 하한을 쓴다. |

## 프로젝트 100점 근거 루브릭

가중치는 공식 표준이 아니라, 빠진 증거 영역이 점수를 숨기지 않도록 정한 프로젝트 기준이다. 각 영상은 단위 표본이며, 개발·튜닝에 쓴 영상은 독립 held-out 표본으로 세지 않는다. 미검토, unknown, unclear, 누락은 성공으로 간주하지 않는다.

| 평가 영역 | 배점 | 만점을 위한 증거 |
|---|---:|---|
| Source timing 및 렌더링 | 20 | source frame/PTS 구조 보존, 실제 표시 프레임과 pose overlay의 일치, 내부 공백의 stale pose 차단 |
| 투수 식별 및 연속성 | 20 | 카탈로그의 투수가 선택되고, pose가 같은 사람에 연결되며, 전 구간에 identity switch가 없음 |
| 장면 및 투구 범위 | 15 | camera cut 경계와 투구 동작 범위를 사람이 확인하고, 전체 동작을 포함함 |
| 시각 pose 및 landmark 정확성 | 20 | 좌우 관절 매핑·핵심 관절 검토와 독립 기준 좌표 평가가 모두 통과 |
| 재현성 및 원본 보존 | 15 | raw 구조/frame/PTS/segment 경계 정확 일치 및 confidence≥0.30 관절 좌표의 반복 간 1px 이내 합의 |
| 독립 acceptance 표본 | 10 | 동결된 코드/기준의 held-out 표본, complete QC, 보정된 PCK 한계, exact 신뢰 하한 |

90점 이상을 “ready”로 부르려면 점수뿐 아니라 다음 hard gate가 모두 통과해야 한다.

- held-out 영상의 exact one-sided 95% lower bound가 90% 이상이어야 한다.
- 모든 held-out 영상이 판정되어야 한다. unresolved/미검토 영상은 표본에서 빼지 않는다.
- 영상별 **3개의 서로 다른 source frame**에서 pre-release, release-vicinity, follow-through 단계를 지정하고 COCO-17 17개 관절을 visible, labeled-occluded, 또는 not-visible로 완전히 표시해야 한다.
- PCK 임계값은 annotator 간 불일치와 분석 목적을 보고 먼저 결정해야 한다. 프로젝트는 임계값을 자동으로 정하지 않는다. 미보정 상태에서 점수와 90% 신뢰 하한은 계산·표시해도 90+ ready 판정을 하지 않는다.
- 투수 오인, pose의 다른 사람 연결, 좌우 뒤바뀜, 타임라인 오정렬은 known critical failure다. 그런 사례는 pass로 집계할 수 없다.

hard gate가 충족되지 않으면 weighted 합계가 높아도 표시되는 `process_score`는 89.999점으로 cap된다. 원래 가중 합계는 `weighted_score_before_hard_gate`에 함께 저장해, 근거 준비도와 통과 판정을 구분한다.

3 phase × 17 joint 조건은 이번 프로젝트의 제안된 검토 프로토콜이며 문헌상의 universal requirement는 아니다. 어렵거나 가려진 프레임도 포함하고, 쉬운 프레임만 고르지 않도록 검토자는 phase와 challenge 표본을 함께 기록해야 한다.

## 독립 표본에서 90%를 주장하기 위한 크기

완벽한 성공률을 관찰해도 작은 표본으로 90% 신뢰 하한을 보장할 수 없다. 아래 값은 독립적인 영상 단위 Bernoulli 표본과 exact one-sided 95% Clopper–Pearson 하한을 가정한 계산이다.

| 결과 | 90% correctness 하한 통과 여부 | One-sided 95% lower bound |
|---|---:|---:|
| 20/20 성공 | 아니오 | 86.09% |
| 29/29 성공 | 예 | 90.19% |
| 30/30 성공 | 예 | 90.50% |
| 59/60 성공 | 예 | 92.34% |
| 58/60 성공 | 아니오 | 89.88% |
| 60/60 성공 | 예 | 95.13% |
| 299/299 성공 | 예 | 99.00% |

29개는 0 failures에서 간신히 90% 하한에 도달하는 최소 표본이다. **권장 acceptance 표본은 60개**이며, 한 번의 실패가 있어도 하한이 92.34%다. 여러 프레임이나 동일 영상의 반복 추론 결과는 독립 영상 수를 늘리지 않는다. 표본을 결과를 보고 계속 늘려 통과시켜서는 안 된다. 표본 수와 pass/fail 규칙을 먼저 동결한다.

## 현재 관측 결과

기존 20개 파일럿 산출물을 읽기 전용으로 집계했다.

- 인간 검토 완료 0/20; 모두 `unreviewed`다.
- COCO-17 기준점 annotation 0개다.
- Legacy/optimized와 repeat 비교는 140 clip-pair이며, frame index, PTS/timebase, segment 경계, source-frame count 구조가 140/140에서 정확히 같았다.
- confidence≥0.30인 어깨·팔꿈치·손목·골반·무릎·발목 위치 512,490개 중 99.938%가 반복 실행 간 1px 안에 있었다.
- strict full-array equality는 26/140 pair였다. 작은 float 차이로 strict equality가 깨질 수 있으므로 이를 Pose의 옳고 그름 지표로 쓰면 안 된다.
- 새 루브릭을 현재 annotation에 적용한 점수는 14.991/100이다. 재현성 영역만 근거가 있어 거의 15점을 얻었고, 사람 검토·독립 표본·landmark 기준점이 없으므로 나머지는 0점이다. held-out 표본은 0개이며 90+ ready는 false다.
- 기존 CLIP 실험은 장면 후보를 거르는 근거이지, 수정된 `shot_first + CLIP + RT-DETR + ViTPose` 전체 경로가 GPU에서 다시 추출되어 정확한 Pose를 만들었다는 근거는 아니다.

이 점수는 기존 60점 등의 주관 평가를 사후 보정한 수치가 아니다. 위의 새 rubric을 현재 증거에 기계적으로 적용한 baseline이다.

## 구현된 검증 및 QC 흐름

1. Viewer는 브라우저가 제시하는 프레임의 `metadata.mediaTime`을 받아 PTS timeline으로 pose를 찾는다. 12ms보다 먼 pose는 overlay하지 않고, sparse/internal gap에서 가장 가까운 pose를 오래 붙이지 않는다. 추출 segment 바깥도 숨긴다. `requestVideoFrameCallback` 미지원 브라우저는 currentTime fallback을 쓰며, 화면에서 정확 동기화를 확인했다는 주장은 수동 QC로 남긴다.
2. Viewer annotation은 `development` 또는 `held_out` split, displayed-frame sync, pitcher identity, track continuity, camera cut/coverage, 좌우 mapping, critical-joint 시각 검토를 기록한다.
3. 원본 영상에서 COCO-17 지점을 클릭해 frame index, PTS, source pixel 좌표, visibility를 내보낼 수 있다. Viewer에는 추론 skeleton과 함께 reference point가 표시된다.
4. `finalize_2d_pilot`는 기존 Parquet review를 동일한 `video_id` + `video_asset_id` + `pitch_uid`에서만 보존한다. JSON annotation을 추가로 가져올 수 있다. 식별자가 다르거나 불명확한 annotation은 오류로 중지한다.
5. 수동 landmark와 Raw NPZ 좌표를 비교해 px 오차와 `PCK@0.05`(detected pitcher box diagonal로 정규화한 프로젝트 지표)를 계산한다. 이것은 official COCO OKS/AP가 아니다. COCO OKS를 보고하려면 COCO 평가 프로토콜에 맞는 기준 scale/annotation이 필요하다.
6. Scorecard는 weighted point score, domain별 근거 수, held-out 성공/실패/unresolved, one-sided exact 95% 하한을 분리해 기록한다. 캘리브레이션되지 않은 PCK threshold는 옵션을 생략하고, 이때 90+ 판정을 차단한다.

## 실행 순서

### 1. 개발 표본으로 오류 수정

Viewer에서 기존 20개를 `development / tuning`으로 표시한 채 review한다. Brubaker, Quintana, Farmer는 알려진 회귀 사례로 계속 포함한다. 세 시점의 landmark를 기록하고 CLIP/segment 변경을 확인한다. 여기서 나온 수치는 튜닝용이며 held-out 점수로 쓰지 않는다.

### 2. 별도 60개 표본 구성 및 기준 동결

기존 20개 개발 표본과 분리된 catalog/output root를 사용한다. catalog에서 metadata-only 층화 표본을 만든 뒤, 동결한 코드와 설정으로 같은 60개를 독립 output root 두 곳에서 추출한다. 두 run의 파일은 finalizer가 구조/PTS와 반복 Pose 좌표를 비교할 수 있도록 `optimized_1`, `optimized_2`라는 폴더명으로 둔다. 대규모 GPU 추출은 이 조사/구현에서 실행하지 않았다.

```bash
ROOT=/path/to/heldout_validation
CATALOG="$ROOT/catalog"
RUNS="$ROOT/benchmarks/verified"
CACHE="$ROOT/video_cache"

# Local/offline metadata catalog. Repeat --source for more source shards.
./ts_env/bin/python -m timeseriesdataset.v2 pilot \
  --source /path/to/picklebot_source.parquet \
  --output "$CATALOG" --sample-limit 100 --seed 2026 \
  --sampling-strategy stratified

# Extract the same deterministic 60-pitch sample twice after freezing the pipeline.
mkdir -p "$RUNS/optimized_1" "$RUNS/optimized_2" "$CACHE"
cp -a "$CATALOG/catalog" "$RUNS/optimized_1/catalog"
cp -a "$CATALOG/catalog" "$RUNS/optimized_2/catalog"

for RUN in optimized_1 optimized_2; do
  RUN_ROOT="$RUNS/$RUN"
  if [ "$RUN" = optimized_1 ]; then REQUIRE_CACHED=0; else REQUIRE_CACHED=1; fi
  TIMESERIESDATASET_OUTPUT_ROOT="$RUN_ROOT" \
  PICKLEBOT_EXTRACTION_MODE=optimized \
  PICKLEBOT_VIDEO_CACHE_DIR="$CACHE" \
  PICKLEBOT_KEEP_VIDEO_CACHE=1 PICKLEBOT_REQUIRE_CACHED_VIDEO="$REQUIRE_CACHED" \
  PICKLEBOT_FORCE_REPROCESS=1 \
  python -m timeseriesdataset.v2 extract \
    --dataset-root "$RUN_ROOT" --sample-limit 60 --seed 2026
done
```

`ROOT`와 source 파일 경로는 실제 원격 작업공간으로 바꾼다. video cache는 두 run에서 공유해 다운로드를 반복하지 않는다. 실행 전 metadata-only dry-run과 `extract --dry-run`으로 선택 개수가 60인지 확인한다.

코드, 모델 fingerprint, CLIP/shot threshold, PCK threshold, annotation protocol을 동결한 뒤 새 표본을 `independent held-out`으로 review한다. PCK threshold는 복수 검토자의 기준 좌표 차이와 downstream 분석 허용오차를 검토한 뒤 선언한다. 최소 29개 무실패는 90% 하한을 넘기지만, 60개를 권장한다. 실패가 나오면 표본 계획을 바꿔 사후 통과시키지 말고 원인을 수정한 뒤 새 held-out 표본을 수집한다.

### 3. Annotation JSON을 Parquet에 반영하고 점수 재계산

QC Viewer에서 각 클립을 검토해 annotation JSON을 저장한다. JSON들은 `--import-annotation-json` 옵션을 반복해 넘긴다. finalizer를 다시 실행하면 동일 ID의 이전 review도 보존된다.

```bash
cd /Users/changmin/Documents/ChatGPT/TimeSeries
./ts_env/bin/python -m timeseriesdataset.finalize_2d_pilot \
  --pilot-root timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031 \
  --benchmark-root timeseriesdataset/output/mlb_pitch_dataset_v2_2d_pilot_20261031/benchmarks/verified \
  --import-annotation-json /path/to/review/video-1_annotation.json \
  --import-annotation-json /path/to/review/video-2_annotation.json
```

새 60개 run은 원래 20개 `pilot_video_manifest.parquet`를 사용하지 않는다. finalizer가 v2 catalog와 Raw extraction `manifest.csv`를 exact `video_asset_id` + `pitch_uid`로 연결해 더 큰 표본을 Viewer로 만든다.

```bash
./ts_env/bin/python -m timeseriesdataset.finalize_2d_pilot \
  --pilot-root "$ROOT/qc_review" \
  --catalog-root "$CATALOG" \
  --benchmark-root "$RUNS" \
  --raw-root "$RUNS/optimized_1/raw" \
  --video-cache-dir "$CACHE" \
  --evaluation-split held_out
```

Viewer에서 각 clip의 annotation JSON을 저장한 뒤, 같은 경로 인자와 `--import-annotation-json <JSON>`를 반복해 finalizer를 다시 실행한다. 정확한 동일 ID의 기존 QC annotation은 보존된다. threshold 보정과 합의 절차가 끝난 뒤에만 `--pose-accuracy-threshold <calibrated-pck>`를 추가한다. 계산 결과는 `pilot_qc_scorecard.json`, `pilot_qc_annotations.parquet`, Viewer에 반영된다.

## 미완료된 사용자 환경 검증

- 새 gap-aware Viewer를 실제 Chrome/Edge 재생 환경에서 VFR, 29.97/59.94fps, seek, 내부 frame drop, nonzero PTS origin, B-frame, segment 경계로 육안 검증해야 한다. 자동화된 브라우저 프레임 픽셀 비교는 이 변경에서 실행하지 않았다.
- 현재 20개 영상에 직접 landmark annotation을 하지 않았다. 따라서 현재 PCK는 생성되지 않았으며 scorecard는 90+를 거부한다.
- CLIP 변경이 실제 추출 결과를 개선하는지 새 output root와 동일 cached video를 사용해 RT-DETR + ViTPose end-to-end로 재실행해야 한다. CUDA 원격 연결이 없는 이번 로컬 환경에서는 GPU 추출을 시작하지 않았다.
- 새 held-out 표본은 아직 없다. 기존 20개는 알려진 문제를 포함하고 이미 개선 논의에 사용했으므로 독립 테스트로 승격할 수 없다.

## 출처

- COCO keypoint 평가 공식 문서: https://github.com/cocodataset/cocodataset.github.io/blob/master/dataset/keypoints-eval.htm
- NIST exact binomial confidence bounds: https://www.itl.nist.gov/div898/software/dataplot/refman2/auxillar/exacbici.htm
- NIST Technical Note 2119, Clopper–Pearson interval: https://nvlpubs.nist.gov/nistpubs/TechnicalNotes/NIST.TN.2119.pdf
- MDN `requestVideoFrameCallback`: https://developer.mozilla.org/en-US/docs/Web/API/HTMLVideoElement/requestVideoFrameCallback
- PyAV `Frame.pts` and `Frame.time_base`: https://pyav.org/docs/stable/api/frame.html
