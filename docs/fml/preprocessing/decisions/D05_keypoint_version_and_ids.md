# D05. keypoint 버전: v1 추출본 유지 + v2 manifest 의 식별 정보·label 결합

| 항목 | 내용 |
|---|---|
| decision_id | D05 |
| 상태 | 결정 (사용자 결정, 2026-11-06) |
| 결정자·날짜 | 전처리 담당, 2026-11-06 |
| 영향 | 모든 단계의 입력. `data/raw/manifest_ids.csv`, `data/labels/` |

## 질문

팀이 전달한 v2 자료(`manifest_v2_full.csv`, 132열)는 처음 받은 v1 자료(`GerritCole.zip`, manifest 67열)와 같은 영상 6,131개다.
keypoint 를 v2 로 바꿔야 하는가?

## 확인한 사실

| 항목 | v1 (사용 중) | v2 |
|---|---|---|
| 영상 | 6,131개 | 같은 6,131개 (`video_id` 집합 동일, 영상 hash 99.7% 동일) |
| 검출·pose 모델, revision, 정밀도(fp16), 전처리 | — | v1 과 동일 |
| 구간 선택 방식 | `auto` | `pitcher_selector_v2_provisional_auto` |
| 예시 1개 (`play-00cd1954…`) | frame 77–404 (328) | frame 19–407 (389) |
| 같은 frame 좌표 차이 | — | 중앙값 0.0075 px, 최대 5.5 px (fp16 GPU 연산 차이 수준) |
| 식별 정보 | `play_id`, 날짜 group_key | `pitch_uid`, `video_asset_id`, `game_pk`, `at_bat_number`, `pitch_number` 추가 |
| QC 열 | 일부 | `qc_decision`, `bone_length_anomaly_*` 등 추가 (v2 추출 결과 기준) |
| release 필드 | — | `release_event_frame` 전부 비어 있음 (`not_reviewed`) |
| camera_view | 전부 unknown | 전부 unknown |

차이는 "같은 데이터를 구간 선택기만 바꿔 다시 추출한 것"이다. 겹치는 frame 의 좌표는 실질적으로 같지만, 구간 시작점이 바뀐 클립은
onset 앞(준비 자세) 길이가 달라져 stance L·onset 검출이 일부 바뀔 수 있다.

## 결정

**keypoint 는 v1 을 그대로 쓴다** (사용자 결정). 지금까지의 전처리·feature 결과와 검증이 v1 기준이고, 좌표 자체는 사실상 같다.
v2 에서는 다음만 가져온다 (`prepare_inputs.py`):
- 식별 열: `pitch_uid`, `video_asset_id`, `game_pk`, `pitcher_mlbam_id`, `at_bat_number`, `pitch_number` (`video_id` 로 1:1 결합)
- label·context: `candidate_manifest.csv` → `data/labels/labels_context.csv` (pose 입력과 분리)
- 구종 4개 수정: v1 manifest 의 `pitch` 가 v2·candidate 와 다른 4개는 candidate 의 `pitch_type_normalized` 를 따른다
  (FF→SI 3개, SI→FF 1개). 원래 값은 `pitch_v1` 열에 남김.

v2 의 QC 열은 v2 keypoint 를 평가한 값이라 **v1 keypoint 에 쓰지 않는다.**

## 확인 결과

- `pitch_uid` 6,131개 모두 고유 → 이 자료에서는 한 투구 = 영상 하나 (복수 영상 문제 없음).
- `game_pk` 227개 ↔ 날짜 227개가 1:1 (더블헤더 없음) → 예전 날짜 grouping 과 같은 game 구분. 이름과 출처(`group_source = game_pk`)만 바뀜.
- raw keypoint 파일 5,977개의 sha256 을 `manifest_ids.csv` 의 `raw_sha256` 에 기록 (`keypoint_file` 없는 154개 제외).
- 볼카운트(`balls`, `strikes`, `outs_when_up`)는 4,141개(67.5%)에 있고, 있는 행은 모두 `pre_pitch` 근거가 있다.
  주자·점수·팀·구장 열은 전부 비어 있다.
- `pitch_result_source` 는 Ball / Called Strike 뿐: picklebot 원천이라 **타자가 치지 않은 투구만** 있다 (표본 한계).
- `identity_method` 는 전부 `url_sha256_fallback` (영상 URL hash 로 투구와 연결).

## 남은 불확실성

- 팀원이 v2 keypoint 로 작업하면 구간 경계 차이 때문에 일부 클립의 이벤트·L 이 우리 결과와 다를 수 있다. 결과를 맞춰 볼 때 keypoint 버전을 먼저 확인한다.
- v2 로 바꿀 때는 `config_gerrit_cole.yaml` 의 `raw_dir`·`manifest` 만 바꾸고 전체를 다시 실행하면 된다 (`prepare_inputs.py` 의 `RAW_VERSION` 도 갱신).
