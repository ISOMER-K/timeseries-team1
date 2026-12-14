# Darvish `game_pk` 확보 · 검증 기록 (2026-11-25)

데이터셋에 `game_pk` 가 전부 비어 있어서 (Statcast join `not_requested`), MLB 공식 기록으로 날짜 → `game_pk` 를 찾고 세 가지로 검증했다.
**아직 manifest · 전처리 결과에는 반영하지 않았다** (반영 방법은 담당자 확인 후).

## 방법
1. statsapi.mlb.com 에서 다르빗슈(MLBAM 506433) 2016–2023 등판 기록(game log) 조회 — 정규시즌 + 포스트시즌, 193경기.
   등판 기록이라 팀 이적(2017 Rangers→Dodgers)과 상관없이 그날 던진 경기가 바로 나온다. 같은 날 등판 2회는 없음.
2. 데이터셋 날짜 183개를 등판 날짜와 맞춤 → **183/183 일치, 전부 정규시즌** (1 날짜 = 1 game_pk).
3. 브라우저에서 받은 값을 작업 공간으로 옮길 때 SHA-256 으로 대조 (2개 목록 모두 일치).

## 검증 (모두 183/183 통과)
| 검증 | 방법 |
|---|---|
| 홈/원정 | PickleBot 원천의 이닝 Top/Bot (홈 투수는 Top 에 던짐) 과 game log 의 홈/원정 비교 |
| 투구 수 | 날짜별 클립 수 ≤ 그 경기 다르빗슈 투구 수 (최대 비율 0.58) |
| playId 직접 확인 | 날짜마다 클립 1개의 `playId` 를 그 경기 play-by-play(`/api/v1.1/game/{pk}/feed/live`)에서 찾음 → 183개 모두 있음, 투수 = 506433 |

PickleBot 행 연결은 `candidate_manifest.source_row_id` 사용 (5,828행 모두 투수 Darvish, `playId` 일치, 날짜 일치).

## 파일
- `data/raw/meta_v2/statsapi/darvish_gamelog_2016_2023.csv` — 원본 등판 기록 (193행)
- `data/raw/meta_v2/statsapi/darvish_date_to_gamepk_verified.csv` — 날짜 → game_pk + 검증 열 (183행, `verified` 전부 True)

## 영향
- 날짜와 game_pk 가 1:1 이라 경기 묶음은 날짜 proxy 와 **완전히 같다** → 전처리 · bank · 수량표 값은 그대로, `game_id` 이름만 바뀐다.
- Notion 기록용: "game_pk = statsapi game log 날짜 매칭 + Top/Bot · 투구 수 · playId 3중 검증" (날짜 자동 대체 아님).

## 반영 방법 후보 (결정 필요)
a. `manifest_ids.csv` 에 game_pk 를 채운 새 파일 + config 경로만 바꿔 다시 실행 (1분, 값 동일)
b. 결과 파일에 `game_pk` 열만 붙이는 새 매핑 표로 split 담당에게 전달 (재실행 없음)
- 참고: 같은 play-by-play 에서 투구별 타석 번호 · 투구 전 볼카운트 · 이닝도 뽑을 수 있다 (M0b 용, PickleBot 보다 공식 출처).
