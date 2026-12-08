# 범용 MLB 투구 위치 예측: Raw Dataset v2 데이터 계약 초안

2026-10-30 기준. 목적: 여러 선수·투구 손·구종·카메라 시점에 대한 2D 포즈 시계열을 공의 홈플레이트 통과 위치와 연결하며, 후속 3D 포즈/공 비행 경로/구장 좌표계로 확장한다.

## 핵심 타깃 확정: MLB 원본 Zone 13개 전체 사용
- **기본 학습 타깃은 Statcast 원본 `zone` 전체 13개 클래스**: `1,2,3,4,5,6,7,8,9,11,12,13,14`. `10`은 표준 구역에 없으며, 11~14(스트라이크존 외부)를 제외하거나 하나로 합치지 않는다.
- `zone_statcast_raw`는 **원본 값 그대로 영구 보존**한다. 원본 zone을 0~12의 별도 클래스 인덱스로 변환하지 않는다.
- `zone_12_custom`은 본 프로젝트의 기본 타깃이 아니며 후속 실험에서 사용자가 별도로 요청할 때만 만든다.
- 누락·비정상 구역 코드는 다른 구역으로 임의 변환하지 않는다. 원본 값은 보존하고 `label_status`와 검토 사유를 남긴다.

## 0. 불변 원칙
1. **한 투구(pitch_event)를 논리적 샘플 기본키로**: `pitch_uid`는 내부 불변 ID, `play_id`(MLB playId), `game_pk`, `at_bat_number`, `pitch_number`, `pitcher_mlbam_id` 등 외부 식별자는 별개로 저장한다. 영상이 여러 개면 `video_asset_id`를 별도 키로 연관한다.
2. **수집값(raw), 조인값(enriched), 추정값(predicted), 전처리값(derived), 정답(label)을 분리**: 원본을 덮어쓰지 않는다. null을 0, unknown, 오른손 등으로 자동 대체하지 않는다.
3. **사전 사용가능성과 사후 관측을 분리**: `available_at` = `pre_pitch` / `pre_release` / `at_release` / `post_release` / `post_play` / `unknown`. 예측 성능 실험에서는 사용가능 시점에 맞게 whitelist를 만든다.
4. **모든 특성의 단위·좌표 기준·출처·버전 저장**: 같은 이름의 좌표라도 2D 이미지 픽셀, 카메라 기준 3D, 구장 기준 3D, Statcast 기준 물리 좌표를 구분한다.
5. **구분**: 투구 위치의 관측값인 `plate_x`, `plate_z`와 `zone`은 ground-truth label; 투수가 의도한 target은 별개이며 보통 관측 불가다.
6. **데이터셋 필터의 편향 기록**: Picklebot-2M은 주로 Ball/Called Strike만 포함하며 전체 MLB 투구의 대표본이 아니다. source/restriction을 저장한다.
7. **기존 raw NPZ 및 탐지 trace는 유지**: 재추출 회피. 추출 이후 enrichment를 수행하여 비용을 절약한다.

## 1. 수집 요구 필드 및 권장 소스
각 데이터 필드에 `source_dataset`, `source_record_id`, `source_version`, `retrieved_at_utc`, `field_status` (`observed`, `source_missing`, `not_requested`, `join_ambiguous`, `estimated`, `invalid`)를 추적한다. 형식은 Arrow/Parquet (테이블형) + NPZ (프레임별 배열) + JSON (가변 메타정보).

### A. 식별·조인·출처 — P0

StatsAPI의 원본 0-based atBatIndex는 statsapi_at_bat_index에 보존한다. at_bat_number는 전체 allPlays index가 유일하고 0부터 연속일 때만 index + 1로 채우며, 그렇지 않으면 비워 두고 review queue에 남긴다. 독립적으로 관측한 번호가 변환값과 충돌하는 경우도 자동 확정하지 않는다. game_pk가 없는 Picklebot pitch는 PBP 후보 playId가 유일하고 관측된 선수·날짜·타석·투구 번호에 충돌이 없을 때만 복구한다. 온라인 모드에서는 catalog의 관측 game_date로 schedule 후보를 찾는다. 조회 날짜 자체는 매칭 증거가 아니며 복수 후보/충돌은 review 대상이다.
- `pitch_uid`, `play_id`, `video_id` (기존 호환), `game_pk`, `at_bat_number`, `pitch_number`, `play_event_index`, `pitch_index_in_game`, `game_date`, `game_start_utc` (가능할 때), `season`, `game_type`.
- `pitcher_mlbam_id`, `pitcher_name_source`, `pitcher_name_display`, `batter_mlbam_id`, `batter_name_source`, `source_row_id`, `source_split`, `original_source_row` (원본 JSON/Parquet에서 무손실 보존).
- `video_link`, `resolved_video_url`, `video_sha256`, `video_bytes`, `source_revision`, `join_method`, `join_confidence`, `join_evidence`, `join_review_status`.
- `playId` URL에서 추출 → game feed/play-by-play의 pitch event playId에 검증 조인 → `game_pk+at_bat_number+pitch_number+pitcher` 등으로 교차검증. 1:N/불일치 시 자동 확정하지 않는다.

### B. 정답 라벨/위치 — P0 (Statcast)
- `zone_statcast_raw` (통상 1–9,11–14), `plate_x_ft`, `plate_z_ft`, `sz_top_ft`, `sz_bot_ft`, `pitch_result_source`, `description`, `type`, `events`.
- `zone_mlb_feed_raw` is an additive provenance field for MLB StatsAPI's event zone. It is retained separately and is **never** mapped into `zone_statcast_raw` or the Statcast 13-class target. This addition prevents a secondary feed field from being mislabeled as Baseball Savant ground truth.
- MLB StatsAPI `plate_x/z` and `sz_top/bot` values are retained as `*_mlb_feed_raw`; they do not populate the Statcast `*_ft` columns or receive a Statcast plate-reference assertion. This avoids silently merging source-specific coordinate conventions.
- `plate_crossing_reference`: `front_of_plate` (~2025), `middle_of_plate` (2026~), `unknown`; `zone_definition_version`/`strike_zone_reference_version`.
- `plate_z_normalized = (plate_z - sz_bot)/(sz_top-sz_bot)`는 별도 derived 값(분모 검증). `zone_12_custom`은 기본적으로 생성하지 않고 명시적 요구가 있을 때만 추가한다. 바깥 11~14는 모두 독립된 정답으로 유지한다.
- `target_type` (`plate_crossing_location`), `label_source`, `label_status`, `label_join_confidence`, `zone_vs_xy_consistency`, `coordinate_unit`, `coordinate_perspective`.

### C. 선수·투구·타석 — P0
- `pitch_type_raw`, `pitch_type_normalized`, `pitch_name`, `p_throws`(투구별), `stand`(타석별), `pitcher_id`, `batter_id`, `fielder_2`(포수).
- `balls`, `strikes`, `outs_when_up`, `inning`, `inning_topbot`, `on_1b`,`on_2b`,`on_3b`, `pitch_number`, `at_bat_number`, `home_score`, `away_score`, `home_team`, `away_team`, `bat_score`, `fld_score`.
- 고급 선택: `pitcher_pitch_count_pre`, `times_through_order`, `pitcher_days_since_prev_game`는 경기별 정확한 투구 순서가 있고, 해당 투구 전까지의 기록만으로 산출 가능할 때 계산한다.
- 외부 roster/인적 정보: `pitcher_height_cm`, `pitcher_weight_kg`, `pitcher_age_at_game`, 좌·우 세부 투구 폼 등은 `source`와 `as_of_date`를 명시하고 별도 선수정보 테이블에 저장.

### D. 투구 물리·3D 궤적 확장 — P1 (사후 관측값이며 모델 입력 기본 금지)
- `release_speed_mph`, `release_spin_rate_rpm`, `spin_axis_deg`, `release_pos_x_ft`, `release_pos_y_ft`, `release_pos_z_ft`, `release_extension_ft`, `effective_speed_mph`, `arm_angle_deg`.
- `vx0_ft_s`, `vy0_ft_s`, `vz0_ft_s`, `ax_ft_s2`, `ay_ft_s2`, `az_ft_s2`, `pfx_x_ft`, `pfx_z_ft`, `api_break_x_arm_in`, `api_break_z_with_gravity_in` (원본 문서 단위 검증하여 저장).
- `ball_flight_parameter_reference` (Statcast y=50ft 기준 등), `ball_trajectory_source`, `ball_trajectory_model_version`. 예측/보간 3D 공 경로는 derived 별도 파일로 저장.
- 주의: Statcast의 `release_pos_*`, `vx0..`, `ax..`는 영상 카메라 3D 절대좌표와 자동으로 동일하지 않음. 단순 1:1 대응 불가.

### E. 구장·환경 — P1
- `venue_mlb_id`, `venue_name`, `park_id`, `stadium_geometry_version`, `home_team_id`, `away_team_id`, `game_pk`, `game_date`, `surface`, `roof_type`, `roof_status`, `weather_temperature`, `wind_speed`, `wind_direction`, `weather_observed_at_utc`, `weather_source`.
- 좌표계 확장: `field_coordinate_frame`, `field_origin`, `field_axis_convention`, `field_unit`, `rubber_anchor`, `home_plate_anchor`, `mound_anchor`, `camera_calibration_refs`, `calibration_error`, `calibration_quality`.
- 구장/팀 이름만으로 정확한 카메라 3D 위치 및 extrinsic을 알 수는 없음. 장면별 대응점/카메라 모델 또는 다중 시점 등 별도 보정 필요.

### F. 영상·카메라 원본 — P0
- `video_asset_id`, `pitch_uid`, `source_url`, `resolved_url`, `sha256`, `duration_s`, `width_px`, `height_px`, `frame_count_declared`, `frame_count_decoded`, `fps_reported`, `codec_name`, `time_base_num`, `time_base_den`, `rotation_degrees`, `pts_valid`, `decode_backend`.
- `camera_view` (`center_field`, `behind_pitcher`, `behind_catcher`, `first_base_side`, `third_base_side`, `side`, `closeup`, `unknown`), `view_confidence`, `view_source` (`manual`, `model`, `unknown`), `camera_mirror_state`, `camera_motion_type`, `zoom_or_crop_change_flag`, `shot_id`.
- 원본 무손실 시퀀스: `frame_indices`, `pts`, `timestamps_sec`, `original_fps`, `scene_cut_score`, `scene_cut_flags`, 프레임별 영상 크기/회전 변동.
- 미래 보정용: 프레임별 카메라/투수 ROI, 기준선/홈플레이트/마운드/러버 등 이미지 keypoint 픽셀 위치와 confidence; intrinsics/extrinsics는 추정 성공 시 별도 derived 저장.
- 원본 MP4는 법적/용량 조건이 허용되는 범위에서 재현 가능하게 보관하거나 재획득 가능한 URL/해시 및 QC 프레임을 보존. Picklebot 데이터의 MIT 메타데이터 라이선스가 중계영상 이용 권리를 자동 허용하지는 않는다.

### G. 프레임별 원본 사람 포즈 — P0

pose_measurement_status=measured는 추론 산출물이 존재함을 뜻하며 학습 가능 판정을 뜻하지 않는다. qc_decision은 pass/review/reject로 분리하고 qc_config_version, 임계값, 이유, 투구 손 기준 어깨·팔꿈치·손목의 usable/연속 valid 비율과 해상도가 알려진 경우의 out-of-bounds 비율을 기록한다. confidence가 0인 관절은 유효로 인정하지 않는다. QC v2는 실제 source timestamp 기반 관절 속도와 COCO 신체 연결 길이 변화를 수치화해 review 사유로 기록한다. 장면 cut과 무효 프레임은 시간 비교에서 제외하며, 빠른 동작·골격 변화는 단독 reject 사유로 쓰지 않는다. 원본 COCO-17 좌표와 confidence는 변경하지 않는다.
- `raw/keypoints/{video_asset_id}.npz`: 기존 `keypoints_xy[T,17,2]`, `keypoint_scores[T,17]`, `frame_indices[T]`, `pts[T]`, `timestamps_sec[T]`, `pitcher_boxes_xyxy[T,4]`, `detector_confidence[T]`, `scene_cut_score[T]` 등을 계속 보존.
- `joint_schema='COCO17'`, `joint_order`, `pixel_origin=top_left`, `axis_direction`, `coord_unit=pixel`, `pose_model`, `pose_model_revision`, `input_bbox_transform`, `pose_backend`, `confidence_semantics`.
- `raw/detections/{video_asset_id}.npz`: `trace_scope=full_video`이면 전체 프레임 인물 후보와 탐지를 보존한다. `trace_scope=shot_selected_shots`이면 전체 원본 frame/PTS timeline과 scene cuts를 보존하되 RT-DETR dense 결과는 제안된 장면에만 기록하고, 프레임별 boolean `detector_coverage_mask`로 미탐지와 미실행을 구분한다. 선택적 `provisional_track_id_by_frame`/`tracking_status_by_frame`은 shot 단위 임시 bbox 연결 근거다. 신원 검토 전의 provisional ID를 MLB 투수 identity로 해석하지 않는다. 유사 후보가 겹치는 ambiguous 프레임에는 선택 bbox와 ID를 남기지 않고 review 상태를 기록한다. 투수 ID가 시각 검토되지 않았거나 tracking 전환 위험을 판정할 수 없으면 `review`/`unknown`으로 남긴다.
- `frame_valid_mask`, `joint_valid_mask[T,17]`, `imputed_mask[T,17]`는 **derived**에 저장하고 raw의 원래 점수와 좌표를 삭제하지 않는다. 누락/occluded/self-occluded/screen-cut/interpolated 구분 권고.

### H. 이벤트와 구간 — P1 (추정/검증 별도)
- `motion_onset_frame`, `peak_knee_height_frame`(PKH/MLS), `stride_foot_contact_frame`(SFC), `maximum_external_rotation_frame`(MER; 순수 2D 판정 불가), `ball_release_frame`(BR), `follow_through_end_frame`.
- 이벤트마다 `timestamp_sec`, `confidence`, `detection_method`, `manual_review_status`, `uncertainty_frames`, `source_video_asset_id` 저장. 미탐지나 불확실 이벤트는 `null` 처리. `release_detection_status=not_run`이면 끝까지 미실행으로 기록.
- `raw_segment_start/end`, `pose_visible_start/end`, `pitch_motion_segment_start/end`, `pre_release_window`, `post_release_window`는 서로 다른 의미로 기록. 학습용 시퀀스는 추론 시점 뒤 프레임을 포함하지 않는다.
- 시간 정규화/DTW 이후 유실되는 `event_delta_ms`와 원본 프레임 타임스탬프를 별도 보존.

### I. 공 검출·릴리스 관측 (확장 P1/P2)
- `raw/ball_tracks/{video_asset_id}.npz`: `ball_box_xyxy`, `ball_center_xy`, `ball_score`, `ball_visible`, `ball_occluded`, `ball_track_id`, `frame_indices`, `timestamps_sec`; 공-손 분리 시점은 **추정 이벤트**.
- 배트·글러브·홈플레이트·마운드 기준 위치는 추가 2D object/keypoint detector로 확장. 30fps 중계 영상에서 공이 검출되지 않을 수 있으므로 `not_observed`를 명시.

### J. QC·구현 추적 — P0

추출 기록은 extraction_execution에 fresh_inference, checkpoint_reused, recovered_artifact, failed를 구분한다. validation_report.json은 schema validity와 연구 준비도를 별도 항목으로 두고, Statcast exact/verified match, 13개 원본 zone 분포, plate_x/z coverage, 선수·구종·투구 손·시즌 표본 수, 추출/재사용 및 raw 파일 유무, QC 판정 비율·사유, 중복·미연결·미검증 release 원인을 집계한다. `raw_ready`는 완료된 로컬 NPZ를 뜻한다. `analysis_ready`는 시간축이 검증된 pose 시계열과 측정 pose가 있는 표본으로, QC review를 별도로 표시하며 release 시점이 없어도 일반 시간 분석에 남긴다. `zone_analysis_ready`는 유일하고 검증된 Statcast 조인과 유효 zone을 요구한다. `pre_release_ready`는 여기에 qc_decision=pass, 수동 검증된 release event, 통과한 frame/PTS/timestamp 경계 검증까지 모두 갖춘 pitch만 센다. 하나라도 확인되지 않으면 pre-release 예측 표본으로 세지 않는다.
- `extraction_complete`, `status`, `review_reasons`, `pose_quality_status`, `pose_valid_ratio`, `joint_confident_ratio`, `throwing_arm_joint_triplet_valid_ratio`, `glove_arm_joint_triplet_valid_ratio`, `leg_triplet_valid_ratio`, `pose_jump_score`, `tracking_id_switch_risk`, `scene_cut_count`, `camera_view_review_required`, `label_join_review_required`, `label_conflict_flag`.
- `run_id`, `extractor_git_commit`, `schema_version`, `extraction_fingerprint`, `python_and_packages`, `model_name`, `model_revision`, `preprocessing_version`, `hardware`, `processor_dtype`, `dataset_revision`, `processing_config_sha256`.
- `source_missing`, `not_processed`, `failed`, `unverifiable`, `unknown`는 분리. 데이터 품질 상태를 표본 삭제와 동일하게 취급하지 않는다.

## 2. 권장 디렉터리/테이블 구조
```
dataset/
  source_snapshots/picklebot/source_rows.parquet
  source_snapshots/statcast/statcast_raw_by_date.parquet
  source_snapshots/mlb_feed/game_{game_pk}.json
  catalog/pitches.parquet             # pitch_uid당 1행, IDs + 사전 정보
  catalog/labels.parquet              # pitch_uid당 1행, zone/plate coords + label provenance
  catalog/pitch_physics.parquet       # pitch_uid당 1행, *post-release* 측정값
  catalog/video_assets.parquet        # video_asset_id당 1행, pitch_uid FK
  catalog/venues.parquet              # venue/as_of 별 1행
  catalog/joins.parquet               # pitch_uid별 source join 상태·중복/불일치 evidence
  raw/keypoints/{video_asset_id}.npz
  raw/detections/{video_asset_id}.npz
  raw/ball_tracks/{video_asset_id}.npz  # optional
  derived/events/{video_asset_id}.json
  derived/pose2d/{version}/{video_asset_id}.npz
  derived/pose3d/{version}/{video_asset_id}.npz
  derived/ball3d/{version}/{pitch_uid}.npz
  qc/review_queue.parquet
  configs/schema_version.json
```

## 3. 추출 순서와 비용
- Step 0: Picklebot 전체 metadata를 Arrow projection으로 읽으되 **원본 필드 전체를 보존**(`zone`, `batter`, `count`, `inning`, `pitch_result` 포함). 외부 `play_id` 파싱과 고유 키 생성.
- Step 1: MLB game feed/Statcast를 가능한 날짜·게임 단위로 배치 조인하여 `plate_x/z`, `sz_top/bot`, 안정적 `game_pk`,`pitcher_id`,`batter_id`, physics/context 채움. 애매한 조인은 검토 큐로.
- Step 2: 구종·손·시즌·타자 방향·구역·시점 분포 리포트를 만든 뒤 필요한 video 다운로드/추출을 예약. 고비용 GPU 처리 전 라벨 연결 성공률을 확인.
- Step 3: 원본 MP4 + raw pose + 명시적 탐지 coverage가 있는 detection trace를 보존; fps/pts 원본 유지, 30fps 다운샘플은 derived 단계에서만. `legacy`/`optimized`는 full-video 탐지를 유지하고, opt-in `shot_first`는 전체 frame/PTS timeline에 후보 shot의 dense 탐지만 표시한다.
- Step 4: frame QC, 카메라 view, 투구 이벤트, 릴리스, 공 추적은 별도의 enrichment 모듈로 추가.
- Step 5: 훈련 데이터셋은 task별 view로 생성, allowlist 기반 input filtering. 원본/사후 메타데이터를 통째로 모델에 넣지 않음.

## 4. 사전 사용 가능 시점 (누수 방지)
| 단계 | 입력 예시 | 평가 목적 |
|---|---|---|
| `pre_pitch` | pitcher ID, throwing hand, batter side, balls/strikes, prior history, venue | context baseline |
| `pre_release` | pre-release 2D/3D pose, event timing (현재까지 검출 가능 부분), pitch type only if prescribed/known in scenario | primary model |
| `at_release` | 릴리스 직전/순간 포즈, 영상에서 독립 추정한 hand/ball contact state | 별도 비교 실험 |
| `post_release` | Statcast release_speed/spin/pos, true ball velocity/acceleration/movement, plate_x/z, pitch result | **학습 입력 기본 금지**; target 및 physics-only oracle 비교 |
| `post_play` | called strike/ball, play result, exit velo, 다음 투구/경기 내용 | 결과 분석만 |

**통제 실험:** context only vs single-frame pose vs temporal pose vs context+temporal pose; seen-pitcher future-game split와 unseen-pitcher split을 별도로. 투수/경기/시즌 중첩을 허용하지 않는 그룹링 설정. 구종을 사전 알고 있다고 가정한 경우와 모르고 예측한 경우 분리. baseline 다수 클래스, 구역별 macro-F1, balanced accuracy, calibration, 연속 xy MAE(ft), plate-normalized MAE를 보고.

## 5. 논문·팀원 분석 연결
- 팀의 2026-10-18 시각화는 1,625 투구 PKH~BR* 45,971프레임에서 팔꿈치/무릎의 각도 계산 가능성을 보였음. 높은 계산 가능 비율이 관절 위치의 정확성을 뜻하지 않으며, 이미 보간한 값 포함.
- 팀 전처리 txt의 confidence 0.3 결측 마스크, 짧은 gap 보간, shot cut 분리, 프레임레이트 통일은 **derived recipe**. raw 좌표 보존해야 3D와 다른 필터/정규화 비교 가능.
- 2025년 Kim 외 논문은 HRNet→PoseFormerV2→pelvis-center→DBA/DTW로 대표 동작 차이 분석. **zone 위치 13분류 예측 성공의 증거는 아님**. 3D 추정은 원본의 절대 구장 좌표가 아님.
- 팀 RQ1 일관성, RQ2 위치 연관성, RQ3 위치 예측은 현 구조에서 유지. Pre-release 마스킹과 입력 누수 평가가 핵심.

## 6. 즉시 코드 수정 체크리스트
- [ ] Gerrit Cole 및 FF/SI 하드코딩 제거: pitcher filter/hand/type/season을 config/CLI로 지정, 기본은 전부.
- [ ] 현재 `load_picklebot_metadata`의 projection에 `zone`,`batter`,`count`,`inning`,`pitch_result` 추가하고 source schema 전체 원본 스냅샷 저장.
- [ ] `pitch_uid` + `play_id` + canonical MLBAM IDs + `game_pk` + 외부 join confidence/status 추가.
- [ ] `pitch_labels` 와 `physics` enrichment를 별도 단계 구현; 실패한 join은 fallback으로 틀린 라벨 만들지 않기.
- [ ] `camera_view=unknown`을 정상 미확정 상태로 유지; view + orientation + review confidence 저장.
- [ ] raw PTS/keypoints/detections/해시 유지, 보간/스무딩/다운샘플/미러링/3D/DTW는 versioned derived만.
- [ ] right/left shoulder-elbow-wrist triplet QC 및 tracking identity switch risk 추가; 기존 valid 단일 필터 불신.
- [ ] 정답 기본 클래스는 `zone_statcast_raw`의 **전체 13존(1~9, 11~14)**. 원본 번호를 바꾸거나 구역을 병합하지 않는다.
- [ ] 먼저 100~300개 pilot에서 join 품질, view 혼합, zone/hand/type 분포 검증 후 GPU 수집 확대.

## Sources (public)
- Hugging Face Picklebot-2M: https://huggingface.co/datasets/hbfreed/Picklebot-2M
- Picklebot-130K zone-renumbering note: https://huggingface.co/datasets/hbfreed/Picklebot-130K
- Baseball Savant official CSV field definitions: https://baseballsavant.mlb.com/csv-docs
- MLB play-by-play entry point: https://statsapi.mlb.com/api/v1/game/716390/playByPlay
- Attached team analysis and current pipeline code are the basis for prior-work and current-code comparisons.
