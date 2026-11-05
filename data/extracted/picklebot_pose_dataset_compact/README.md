# Picklebot 투구 pose 데이터 공유본

- 파이프라인 버전: two_pass_segment_v1
- 현재 성공 영상: 100개
- Pose checkpoint: usyd-community/vitpose-base-simple
- Person detector: PekingU/rtdetr_r50vd_coco_o365
- 원본 영상은 포함하지 않았습니다. 이 압축 파일에는 선택된 구간의 landmark 결과와 소량의 QC 이미지가 들어 있습니다.

## 파일 구성

- `clip_manifest.csv`: 현재 파이프라인의 성공 영상만 포함합니다. `keypoint_file`은 압축 해제 폴더 기준 상대 경로입니다.
- `keypoints/`: 영상별 NPZ landmark 파일입니다.
- `qc_examples/pose/`: 각 투수의 대표 pose overlay 이미지 3장씩입니다.
- `qc_examples/segments/` 및 `qc_examples/timelines/`: 카메라 전환과 앞뒤 구간 제외를 보여주는 대표 검출 QC 자료입니다.
- `qc_examples_index.csv`: QC 자료와 영상 ID, 설명을 연결합니다.

## NPZ 주요 배열

- `frame_indices`, `timestamps_sec`: 원본 영상에서의 프레임 번호와 시간
- `keypoints_xy`: 프레임 × COCO-17 관절 × (x, y)
- `keypoint_scores`: 프레임 × 관절 confidence
- `pitcher_boxes_xyxy`: 선택된 투수 bbox. 검출 유효성이 낮은 프레임은 NaN입니다.
- `detector_confidence`, `detector_missed`, `scene_cut_score`: 검출 진단 값
- `segment_start_frame`, `segment_end_frame`: 원본 영상 기준 선택 구간 경계

confidence는 모델의 자체 점수이며 ground truth 기반 정확도가 아닙니다. 구간 선택과 관절 위치는 QC 이미지로 확인해야 합니다.
