# Notion 게시용 초안 (2026-11-26) — 아직 게시 안 함

> **게시 원칙 (사용자 지시 2026-11-26 01:05)**: 기존 Notion 내용(페이지 · 블록 · 우리 담당 섹션 포함)은 **수정 · 삭제하지 않는다.**
> 새 작업 로그 · 새 결정 기록 · "원래 계획과 다른 점" 을 **추가만** 한다. 원래 계획과 다른 부분도 원문은 그대로 두고 새 기록에 '원래 → 실제' 로 적는다.
> 추가 전에 위치와 내용을 사용자에게 보여 주고 확인받는다.

## 1. AI 작업 로그

소유 팀원 / Agent / 작업 ID: 전처리 담당 / Claude / FMPT-DARVISH-T01-T02-T04-20261126
관련 task · 이전 로그: T01, T02, T04 · FMPT-T01-T04-20261125
요청 · 편집 범위: Darvish FF/ST 데이터 연결 · 전처리 · C9 feature · FS/BR QC · 전달 묶음. 계획 수정은 반영하지 않고 후보로 정리.
입력 · version: `mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123` (game_pk 채움), split `Yu_Darvish_FF_ST_game_stratified_v2`, pipeline `pipeline_fmpt`
산출물 · version: run `yu_darvish_fmpt_v4`, bank `fmpt_c9_v2`, 전달 `yu_darvish_fmpt_v4b_final` (v3 · v4 보존)

결정 (사용자): D-008, game_pk 확보 방식, 30fps 단일 세트, split v2 · Development = train, FS · BR 처리 (아래 결정 기록)
저장 결과: 메인 FF 1,043 · SL 643 (train 737/428, val 160/111, test 146/104). FS 기준: FS→BR* [60, 282.1] ms + FS 시점 발목 높이 < 0.10
실행 검증: 누수 3,204/3,204 동일, 메인 독립 재계산 일치, FS 기준 train 재계산 일치, split 대조 충돌 0, game_pk 3중 검증 183/183
미검증 · 실패: Cole · Ohtani 미착수 (데이터 위치 필요), 과거 FML test 중복 미확인
제안 (미반영): B2 60 ms 근거, B10 구종 구성 변화 (train 유지 FF 54% vs SL 49%), B11 두 구종 경기 감소 (RQ2), B5 split 성격, B7 크기 기준, B8 feature 검증
실패 (검증 불합격, 미반영): B1 FS 규칙 수정 승인안 — FS 미검출 431 → 2,240
상태: Darvish 완료 · 전체 부분 완료
다음 첫 작업 · 재개 주의점: 수정 후보 결정 → Cole · Ohtani

## 2. 결정 기록 초안

**D-008** Darvish 슬라이더 class = 원천 ST. 근거: 2016–2023 `pitch_type_raw` 에 SL 0, ST 1,618. 원본 label 유지, `pitch_class` 추가. 다른 투수의 SL 과 일반화하지 않음.

**D-009** 경기 ID: Darvish `game_pk` 는 MLB statsapi 등판 기록(MLBAM 506433)으로 날짜를 매칭하고, 홈/원정(PickleBot Top/Bot) · 투구 수 · playId(경기 play-by-play) 3중 검증 (183/183). 날짜 자동 대체가 아님. 데이터셋 원본 manifest 2개에 반영 (백업 보존).

**D-010** 프레임: 모든 영상을 30fps 로 맞추고 전 시즌을 하나의 세트로 분석. 원본 fps(= 시즌 구간)는 열로 남기고 QC 보고에서만 나눔.

**D-011** split: 분할 담당 v2 (경기 단위, 시즌 · 구종 층화, seed 20261126). Development = train 128경기. 전처리 담당이 대조 (충돌 0).

**D-012** FS 품질: FS→BR* 간격으로 표시 후 메인 제외. 기준은 train 경기만 · 구종 가림 · 성능 보기 전 고정: 유지 [60, 282.1] ms
(위: robust 중앙값 + 3 SD, 아래: 눈 확인 근거 60 ms). 민감도: 제외 안 함 / 기본 규칙 FS 만 / FS 직후 frame 미사용만.

**D-013** BR*: PKH→BR* 정상 범위(train 경기로 계산) 밖이지만 PKH→FS 정상인 투구는 FMPT 복사본에서 정규화하되 메인 제외, 민감도 포함.

**D-014** BR* 정상 범위: train 경기로 계산하고 robust SD 최소값을 3프레임(0.1 s)으로 둔다 (구간 길이가 33 ms 단위라 MAD 가 1프레임으로 뭉개져 범위가 흔들리던 문제). BR 구제 535 → 37.

**(기록) B1 FS 규칙 수정 시도 불합격**: 유지 조건(2·3프레임)이 키포인트 떨림 때문에 FS 미검출을 431 → 2,240 으로 늘려 반영하지 않음. 대안(FS 시점 발목 높이 기준)은 결정 대기.

**D-015** FS 착지 확인 (B1′): FS 시점 앞발목이 착지 위치(BR* 이후 0.3초 중앙값)보다 몸통 길이 0.10 이상 위면 메인 제외.
기준은 train 경기 기본 규칙 FS 높이 99% 분위수(0.070) < 0.10 확인 후 고정. FS 검출 규칙 · feature 값은 바꾸지 않음. 694개 제외 → 메인 FF 1,043 · SL 643.
구종 구성 변화(SL 40.0% → 38.1%)와 fps 차이는 보고서에 명시, 민감도 `include_sens_no_height` · `include_sens_plant`.

**D-016** 과거 FML test 경기 제외 (B12, 11/26 사용자 결정 "선례대로"): 과거 RQ3 FML test 에 쓰인 Darvish 15경기
(출처 `jhkim23/timeseries-team1` 브랜치 `cm` `ff6a1f8`, `test_predictions_target_free.csv`)를 Cole 선례(`prior_test_exposed_games.csv`)처럼
코호트에서 제외. split v2 의 나머지 배정은 그대로, QC 기준은 남은 train 118경기로 다시 고정 (값 변화 없음: [60, 282.1] ms).
245투구 제외 → 메인 FF 968 · SL 587, 경기 161. 분할 담당이 split 을 다시 만들면 같은 스크립트로 재계산.

**D-017** 수정 후보 정리 (11/26 오후, 사용자 "노션 계획 기준대로"): Notion [연구 설계와 실험 방법] 기준으로
B2 60 ms 유지(train 5% 분위수와 같은 투구 제외), B5 v2 경기 단위 split 이 주 평가, B7 크기 기준 투구 자기 값(§3),
B8 train · 구종 가림 feature QC (제외 0 · 표시 18), B10 높이 기준 유지(fps 별 p99 30fps 0.061 · 60fps 0.071 < 0.10),
B11 RQ2 최소 기준은 RQ2 담당이 정함(표 제공), M0b = PickleBot count · inning · 타자 좌우, §2 혼재 점검 실행(camera 는 불가).
run `yu_darvish_fmpt_v6`, 전달 `yu_darvish_fmpt_v6_final` — 투구 · 세트 · QC 기준은 v5 와 동일. 새 확인 B13: delivery(quick/slow) 가 PKH 자세를 크게 바꾸고 구종과 약하게 섞임 → 분석 담당 판단.

## 3. Notion 원래 계획과 다른 점 (초안 — Notion 연결 후 원문과 대조해서 확정)

근거: 인수인계 문서에 옮겨 적힌 Notion 내용 (원문 직접 확인 전). 각 항목 = 원래 계획 → 실제 → 근거 · 결정.

| # | 원래 계획 (Notion) | 실제로 한 것 | 구분 |
|---|---|---|---|
| 1 | 검증된 `game_pk` 필요 (Statcast join 전제) | Statcast join 없음 → MLB statsapi 등판 기록 날짜 매칭 + 3중 검증, 원본 manifest · parquet 에 채움 | 결정 (D-009) · 실행 검증 |
| 2 | D-007: SL/ST 임의 통합 금지 | Darvish 는 SL 0 · ST 1,618 → ST 를 SL class 로 (원본 label 유지) | 결정 (D-008) |
| 3 | 데이터 계약 기본: 시즌 중복 없는 평가 | 분할 담당 split v2 = 시즌 · 구종 층화 (명시적 실험 예외), Development = train | 분할 담당 결정 · 확인 필요 (B5) |
| 4 | T02 Development FS/QC (구체 규칙 없음) | FS→BR* [60, 282.1] ms + FS 시점 발목 높이 < 0.10, train 만 · 구종 가림 · 성능 전 고정 | 결정 (D-012, D-015) · 실행 검증 |
| 5 | (없음) BR* 실패 투구 처리 | FMPT 복사본 s4 에서 PKH→FS 정상 투구 구제, 메인 제외 · 민감도 포함 | 결정 (D-013) |
| 6 | 임계값은 학습 경기만 · 성능 전 고정 | 원 파이프라인의 s4 정상 범위는 전체 데이터로 계산 → train 경기 + 최소 SD 3프레임으로 변경 | 결정 (D-014) |
| 7 | 원래 timestamp 로 실제 duration | 원래 timestamp 를 쓰지만 모든 영상을 30fps 로 맞춤 → 해상도 약 33 ms | 결정 (D-010) · 기록 |
| 8 | unsmoothed event pose | feature 는 평활화 전 좌표. 단 이벤트 검출(PKH · FS · BR*)과 QC(발목 높이)는 평활화 좌표 사용 | 기록 · 확인 필요 |
| 9 | raw 17관절 x/y/conf · timestamp · frame index · mask · lineage 보존 | 원본 keypoint npz 는 데이터셋에 그대로. 우리 결과는 12 role 관절 + frame index · timestamp · mask · lineage 열 | 기록 · 확인 필요 |
| 11 | (없음) 과거 test 경기 처리 (Cole 선례만 있음) | Darvish 과거 FML test 15경기를 코호트에서 제외, 나머지 split 배정 유지 | 결정 (D-016) |
| 10 | M0b 경기 상황 baseline | 경기 상황(볼카운트 등) 미제공 — PickleBot / MLB play-by-play 로 채울 수 있음 | 미완 · 결정 필요 |
| 11 | Cole · Ohtani · Darvish FF/SL | Darvish 만 완료 | 미완 (데이터 필요) |
| 12 | (없음) FS 검출 규칙 수정 시도 | 유지 조건 안 → FS 미검출 급증으로 불합격, 반영 안 함 | 실패 기록 |
| 13 | (없음) 메인 유지율 · 구종 구성 | 메인 53% (bank 대비), SL 40.0 → 38.1%, 두 구종 경기 train 98 | 기록 (B3, B10, B11) |
