# 피치 티핑 실험 데이터 추출 규칙

다르빗슈 `SL` 단독 작업과 비교 실험용 쿠에토·사마자·워커의 추출 계획을 다룬다. 비교 투수의 우선순위는 **쿠에토 파일럿 → 사마자 검증 → 워커 보조 파일럿**이다.

## 이번 요청 · 다르빗슈 슬라이더 단독 추출 및 다운로드

**유 다르빗슈(MLBAM `506433`)의 슬라이더 `SL`만 추출한다. 작업 디렉터리, 영상 다운로드 캐시, 최종 ZIP을 각각 새로 만든다. 다운로드할 때는 새 ZIP `Darvish_v2(sl_only).zip` 파일 하나만 지정해 단독으로 내려받는다.**

| 항목 | 이번 작업에 사용할 값 |
|---|---|
| 입력 | 기존 실행에 사용된 로컬 Picklebot Parquet 세 개, 2016–2023시즌 |
| 후보 수 | `play_id` 중복 제거 후 **1,699개**. MLB 경기 ID 조인, 영상 다운로드 및 포즈 QC 이후의 수는 결과 보고서에서 집계한다. |
| 새 출력 디렉터리 | `timeseriesdataset/output/mlb_pitch_dataset_v2_yu_darvish_sl_20261126/` |
| 새 영상 다운로드 캐시 | 새 출력 디렉터리 안의 `video_cache/` |
| 단독 다운로드 파일 | `timeseriesdataset/output/Darvish_v2(sl_only).zip` |
| 기존 결과 위치 | `timeseriesdataset/output/Darvish_v2(ffstfcsi).zip` 및 `mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123/` |

기존 네 구종은 `FF·ST·FC·SI`이며, 기존 ZIP과 출력 디렉터리는 원래 위치에 보존한다. 새 ZIP의 모든 파일은 새 `SL` 실행에서 가져온다. 원격에서 로컬로 옮길 때는 원격의 새 ZIP 파일 경로를 정확히 지정하고 전송 전후 SHA-256을 대조한다.

## 추출 대상 선정

1. 추가 투수는 포심 `FF`와 슬라이더 `SL` 또는 스위퍼 `ST`에서 **릴리스 전의 무릎 높이, 팔꿈치 굽힘 각도, 동작 구간 시간** 중 하나를 비교할 수 있는 사례를 우선한다. `SL`과 `ST`는 독립된 원본 구종 코드로 유지한다.
2. 싱커 `SI`와 커터 `FC`의 후보 수를 다르빗슈의 `SI` **1,156개**, `FC` **611개**와 각각 비교한다. 전체 개수와 함께 네 구종이 겹치는 시즌 및 같은 경기의 구종별 개수를 확인한다. 후보 수와 포즈 사용 가능 수를 각각 보고한다.
3. 아래 표본 수는 로컬 Picklebot Parquet 세 개에서 `play_id`로 중복 제거한 영상 후보다. 구종별 포즈 품질과 사용 가능 수는 추출 후 확인한다.

## 비교 투수별 추출 계획

세 선수의 공통 본추출 후보는 `FF·SL·SI·FC`다. 파일럿에서는 먼저 `FF·SL`의 릴리스 전 신호를 확인하고, 본추출 판단에 필요한 `SI·FC`의 같은 시즌 수량과 영상 품질을 기록한다.

| 우선순위 | 투수 및 MLBAM ID | FF | SL | SI | FC | 네 구종 합계 |
|---|---|---:|---:|---:|---:|---:|
| 1 | [자니 쿠에토](https://www.mlb.com/player/johnny-cueto-456501) · `456501` | 1,753 | 1,433 | 1,244 | 658 | 5,088 |
| 2 | [제프 사마자](https://www.mlb.com/player/jeff-samardzija-502188) · `502188` | 1,368 | 908 | 1,317 | 759 | 4,352 |
| 보조 | [타이후안 워커](https://www.mlb.com/player/taijuan-walker-592836) · `592836` | 2,971 | 571 | 948 | 685 | 5,175 |

1. **쿠에토**는 2016년 6월 10일 다저스전(`game_pk=447779`)에서 시작한다. 로컬 후보는 `FF` 17, `SL` 14, `SI` 10, `FC` 11개다. 앞무릎 높이와 다리 들기 중 정지 시간으로 빠른 투구와 몸통을 돌리는 투구의 차이를 측정한다. 같은 주자 상황과 투구 자세에서 `FF–SL` 차이가 2016년 다른 경기에도 나타나는지 확인한다. 2016년의 네 구종 후보는 `393 / 313 / 362 / 291`, 2022년은 `196 / 232 / 254 / 256`개다. 2022년에 재현되는지도 확인해 본추출 범위를 잡는다. [2016년 투구 동작 분석](https://www.baseballprospectus.com/news/article/29525/outta-left-field-do-cuetos-shimmies-work/) · [MLB 기준 경기](https://www.mlb.com/video/game/447779)
2. **사마자**는 스트레치에서 세트에 들어간 순간부터 앞다리 동작이 시작되기까지의 시간을 측정한다. 2015년 8월 14일 컵스전과 8월 24일 보스턴전이 공개 비교의 기준이다. 2015년은 로컬에 없으므로, 별도 영상 확보 시 두 경기의 구종과 `game_pk`를 확인해 긍정 사례로 사용한다. 로컬 검증은 네 구종 후보가 모두 있는 2016년(`506 / 272 / 320 / 224`)과 2019년(`454 / 267 / 274 / 352`)에서 시작한다. 본인이 2015년에 동작을 수정했다고 밝혔으므로 로컬 영상에서 시간 차이가 재현될 때 본추출 후보로 올린다. [사마자 발언과 영상 비교](https://blogs.fangraphs.com/instagraphs/lets-watch-jeff-samardzija-tip-some-pitches/)
3. **워커**는 티핑이 의심된 2021년 9월 11일 양키스전(`game_pk=632551`)에서 시작한다. 로컬 후보는 `FF` 28, `SL` 14, `SI` 3, `FC` 0개다. 공개 보도에 구체적인 관절이나 시간 단서가 없으므로 같은 주자 상황에서 앞무릎 높이, 팔꿈치 각도, 세트 정지 시간을 탐색한다. 네 구종 비교는 2022년 후보(`428 / 212 / 126 / 99`)에서 검증한다. 2023년에는 `SL` 0개, `ST` 40개이므로 스위퍼를 분석할 경우 별도 비교로 기록한다. [당시 MLB 보도](https://www.mlb.com/yankees/news/giancarlo-stanton-homers-causes-benches-to-clear-vs-mets) · [MLB 기준 경기](https://www.mlb.com/video/game/632551)

세베리노와 스트리플링은 이전 파일럿 후보로 기록한다. 이번 네 구종 비교는 싱커와 커터 수량을 함께 반영해 위 세 선수부터 진행한다. 로컬 `SI/FC`는 세베리노 `28/225`, 스트리플링 `153/50`개다. [이전 후보 계획](superpowers/plans/2026-11-26-pitch-tipping-extraction.md)

## 경기 ID 및 원본 보존

1. `metadata`에서 로컬 Parquet를 명시한다. 선수·구종 제한은 이 실험에서만 명시적으로 적용한다. Picklebot 스냅샷에는 MLBAM ID가 없으므로 후보 생성은 선수명으로 시작한다.
2. `enrich --cache-only`로 저장된 MLB 플레이 바이 플레이(PBP)를 적용한다. 미해결 건이 남으면 명시적으로 `enrich --online`을 실행한다. 유일한 `play_id`로 PBP를 찾고 관측된 경기 날짜, 투수, 타석 및 투구 번호에 충돌이 없는지 확인한다. PBP의 투수 ID를 각 작업의 MLBAM ID와 대조한다. 필요 시 경기 ID 복구 후 `enrich --offline --statcast-csv`로 구종을 대조한다.
3. 추출 승인 목록의 모든 투구에 검증된 `game_pk`, `play_id`, `pitch_uid`, `pitcher_mlbam_id`, 구종 코드 및 `video_asset_id`가 있어야 한다. 조인 실패·충돌, 구종 불일치 및 식별 근거가 부족한 건은 근거와 함께 검토 큐에 남긴다. 일부만 확인되면 버전이 분리된 승인 대상 카탈로그에 확인된 투구와 그 영상만 담아 실행한다. 날짜는 경기 검색에만 사용한다.
4. 카탈로그·후보 매니페스트·`raw/manifest.csv`의 `game_pk`를 `pitch_uid`와 `video_asset_id`로 전수 대조한다. 원본 NPZ, 탐지 기록, 소스 스냅샷, 체크포인트와 추론 fingerprint를 보존한다. 정규화와 관절 파생값은 버전이 부여된 산출물에 저장한다. [MLB Pitch Dataset v2 데이터 계약](mlb_pitch_dataset_v2_data_contract.md)

## 다르빗슈 SL 실행 순서

저장소 루트에서 실행한다. `PITCH_EXTRACT_PYTHON`은 작업 환경의 Python으로 지정할 수 있다. 새 출력 경로를 최초 사용하기 전에 비어 있는지 확인한다.

```bash
PITCH_EXTRACT_PYTHON="${PITCH_EXTRACT_PYTHON:-python}"
PITCH_SOURCE_DIR=timeseriesdataset/output/mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123/source_snapshots/picklebot
PITCH_SL_ROOT=timeseriesdataset/output/mlb_pitch_dataset_v2_yu_darvish_sl_20261126

"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 metadata \
  --source "$PITCH_SOURCE_DIR/source_rows_00000.parquet" \
  --source "$PITCH_SOURCE_DIR/source_rows_00001.parquet" \
  --source "$PITCH_SOURCE_DIR/source_rows_00002.parquet" \
  --output "$PITCH_SL_ROOT" --pitcher-names "Yu Darvish" --pitch-types SL \
  --seasons 2016,2017,2018,2019,2020,2021,2022,2023 --seed 2026

"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 enrich --dataset-root "$PITCH_SL_ROOT" --cache-only
```

`--cache-only`는 새 출력 디렉터리에 저장된 PBP를 읽는다. 캐시가 없거나 불충분하면 MLB API에 접근할 수 있는 환경에서 `enrich --dataset-root "$PITCH_SL_ROOT" --online`을 명시적으로 실행한다. 경기 ID 규칙을 통과한 카탈로그에 아래 명령을 적용한다. `--dry-run`의 선택 건수와 승인 목록을 대조한 후 실제 `extract`를 실행한다. 모델 및 CUDA는 실제 추출 단계에서만 사용한다.

```bash
"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 extract --dataset-root "$PITCH_SL_ROOT" \
  --pitcher-ids 506433 --pitch-types SL --seed 2026 --dry-run

PICKLEBOT_VIDEO_CACHE_DIR="$PITCH_SL_ROOT/video_cache" \
PICKLEBOT_KEEP_VIDEO_CACHE=1 \
PICKLEBOT_REQUIRE_CACHED_VIDEO=0 \
PICKLEBOT_DETECTOR_REVISION=457857cec8ac28ddede40ecee9eed2beca321af8 \
PICKLEBOT_VITPOSE_REVISION=a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45 \
"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 extract --dataset-root "$PITCH_SL_ROOT" \
  --pitcher-ids 506433 --pitch-types SL --seed 2026

"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 validate --dataset-root "$PITCH_SL_ROOT"
"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 report --dataset-root "$PITCH_SL_ROOT"
```

## 비교 투수 실행 순서

저장소 루트에서 선수별 후보 카탈로그를 만든다. 초기 시즌은 위 파일럿 계획을 따른다. 결과 디렉터리는 `timeseriesdataset/output/mlb_pitch_dataset_v2_pitch_tipping_20261126/` 아래의 `johnny_cueto`, `jeff_samardzija`, `taijuan_walker`이며, 그 아래 `catalog_v1`에는 후보 카탈로그, `pilot_v1`에는 승인된 파일럿의 카탈로그와 출력, `full_v1`에는 승인된 본추출의 카탈로그와 출력을 둔다.

```bash
PITCH_EXTRACT_PYTHON="${PITCH_EXTRACT_PYTHON:-python}"
PITCH_SOURCE_DIR=timeseriesdataset/output/mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123/source_snapshots/picklebot
PITCH_COMPARISON_ROOT=timeseriesdataset/output/mlb_pitch_dataset_v2_pitch_tipping_20261126

pitch_candidate_catalog() {
  local pitcher_name="$1" output_root="$2" seasons="$3"
  "$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 metadata \
    --source "$PITCH_SOURCE_DIR/source_rows_00000.parquet" \
    --source "$PITCH_SOURCE_DIR/source_rows_00001.parquet" \
    --source "$PITCH_SOURCE_DIR/source_rows_00002.parquet" \
    --output "$output_root" --pitcher-names "$pitcher_name" \
    --pitch-types FF,SL,SI,FC --seasons "$seasons" --seed 2026
  "$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 enrich --dataset-root "$output_root" --cache-only
}

pitch_candidate_catalog "Johnny Cueto" "$PITCH_COMPARISON_ROOT/johnny_cueto/catalog_v1" 2016,2022
pitch_candidate_catalog "Jeff Samardzija" "$PITCH_COMPARISON_ROOT/jeff_samardzija/catalog_v1" 2016,2019
pitch_candidate_catalog "Taijuan Walker" "$PITCH_COMPARISON_ROOT/taijuan_walker/catalog_v1" 2021,2022
```

각 후보 카탈로그에서 경기 ID 검증을 끝낸 뒤 `pitch_uid`로 투구와 영상·조인 행을 함께 골라 `pilot_v1` 카탈로그를 작성한다. 워커는 검증된 `game_pk=632551`의 `FF·SL`부터 고른다. 쿠에토도 기준 경기의 `FF·SL`부터 시작한다. 사마자는 2016년과 2019년에 `FF·SL`을 함께 확보할 수 있는 경기의 스트레치 영상을 고른다. 파일럿에서 카메라 시점·주자 상황을 맞추고, 경기별 두 구종의 시간·각도 분포 및 포즈 QC 통과 수를 보고한다.

승인된 실행 디렉터리와 MLBAM ID를 아래에 넣는다. 예시는 쿠에토 파일럿이다. 사마자에는 `jeff_samardzija/pilot_v1`와 `502188`, 워커에는 `taijuan_walker/pilot_v1`와 `592836`을 적용한다. 파일럿에서 같은 조건의 다른 경기에도 신호가 반복되고 `SI·FC` 표본을 확보할 수 있으면, 해당 시즌의 승인 카탈로그를 `full_v1`에 만들고 `PITCH_CODES=FF,SL,SI,FC`로 실행한다.

```bash
PITCH_RUN_ROOT="$PITCH_COMPARISON_ROOT/johnny_cueto/pilot_v1"
PITCH_RUN_PITCHER_ID=456501
PITCH_CODES=FF,SL

"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 extract --dataset-root "$PITCH_RUN_ROOT" \
  --pitcher-ids "$PITCH_RUN_PITCHER_ID" --pitch-types "$PITCH_CODES" --seed 2026 --dry-run

PICKLEBOT_VIDEO_CACHE_DIR="$PITCH_RUN_ROOT/video_cache" \
PICKLEBOT_KEEP_VIDEO_CACHE=1 \
PICKLEBOT_REQUIRE_CACHED_VIDEO=0 \
PICKLEBOT_DETECTOR_REVISION=457857cec8ac28ddede40ecee9eed2beca321af8 \
PICKLEBOT_VITPOSE_REVISION=a93ac0c67e0b7e2c55287d21d4c460c8f3c54d45 \
"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 extract --dataset-root "$PITCH_RUN_ROOT" \
  --pitcher-ids "$PITCH_RUN_PITCHER_ID" --pitch-types "$PITCH_CODES" --seed 2026

"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 validate --dataset-root "$PITCH_RUN_ROOT"
"$PITCH_EXTRACT_PYTHON" -m timeseriesdataset.v2 report --dataset-root "$PITCH_RUN_ROOT"
```

## 포즈 QC 및 인수 조건

- 같은 카메라 시점·투구 자세(`windup` 또는 `stretch`)·주자 상황의 영상을 비교한다. 골반 대비 앞무릎 최고 높이, 무릎 들기 시작→최고점→앞발 착지 시간, 세트 정지 시간, 동일 이벤트의 2D 팔꿈치 굽힘 각도를 측정한다. 팔꿈치 각도에는 어깨–팔꿈치–손목 좌표를 사용한다. 손목 움직임과 고개 방향은 분석 변수에서 제외한다.
- 원본 PTS로 시간을 계산한다. 관절 가림, 화면 전환, 잘린 구간, 불확실한 착지·릴리스 프레임은 해당 측정의 검토 항목으로 남긴다. 경기 단위로 재현성을 확인한다. 릴리스 전 입력은 데이터 계약의 allowlist를 적용하고 구종, 투구 결과, 릴리스 후 물리값은 입력에서 제외한다. Statcast 구역 `1–9, 11–14`를 원본대로 유지하고 `10`, null, 무효 값은 미매핑으로 남긴다.
- 검증 보고서에 후보, ID 조인, 추출 완료, 포즈 QC 및 릴리스 전 사용 가능 수를 투수·시즌·구종·경기별로 기록한다. 실패와 검토 건의 사유도 포함한다.
- 새 ZIP에 승인된 `SL` 작업의 카탈로그·조인 근거·매니페스트·포즈 NPZ·탐지 기록·검증 보고서를 담는다. ZIP을 검사해 모든 투구가 `506433 / SL`이며 유효한 `game_pk`를 갖는지 확인한 뒤 **`Darvish_v2(sl_only).zip`만 단독 다운로드**한다.
