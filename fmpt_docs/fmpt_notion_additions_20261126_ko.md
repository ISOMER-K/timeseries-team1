# Notion 추가 계획 (2026-11-26) — 원문 대조 후, 승인 전

원칙: 기존 블록 · 행 · 페이지는 **수정 · 삭제하지 않는다.** 아래 4곳에 **새 블록 / 새 행만 추가**한다.
원문 확인: FMPT · AI CONTEXT, AI 협업 규칙(11/21), 결정한 내용과 남은 선택(D-001–D-007), 연구 설계와 실험 방법(11/24),
코드 구현 현황과 인수인계(11/24), AI 작업 로그 DB(행 4개, 최신 11/24) — 2026-11-26 01:30 브라우저로 읽음.

---

## ① AI 작업 로그 DB — 새 행 1개 (기존 행 형식 그대로)

- 기록: `염준호 · Claude · Darvish FF–SL 데이터 연결 · 전처리 · C9 feature (v4b)`
- 날짜: 2026-11-26 (작업 11/25–11/26) · 상태: **부분 완료** · 검증: **실행 검증**
- 소유 팀원: 염준호 · 작성자·Agent: 염준호의 Claude · Agent: Claude · 작업 ID: `YJH-Claude-FMPT-DARVISH-20261126`
- 다음 행동: 수정 후보 B2 · B10 · B11 결정 → Cole · Ohtani FF/SL 자료 확보 → 분석 담당에 전달
- 관련 문서: 연구 설계와 실험 방법 · 결정한 내용과 남은 선택 · 코드 구현 현황과 인수인계
- 본문:
  - 범위: 준호 담당(데이터 연결 → 공통 feature) 중 Darvish FF/ST. T01 identity · 확보 수량, T02 development FS/QC, T04 C9 bank, 분할 담당과 투구 목록 · split 대조.
  - 실제 변경: game_pk 확보 (MLB statsapi 등판 기록 + 3중 검증 183/183) 후 데이터셋 원본 manifest 2개 · `catalog/pitches.parquet` 에 채움 (백업 보존, 사용자 지시).
    전처리 run `yu_darvish_fmpt_v4` (모두 30fps, 전 시즌 단일 세트), bank `fmpt_c9_v2`, 전달 `yu_darvish_fmpt_v4b_final`.
  - 결과: bank FF 1,925 · SL 1,279 → 메인 FF 1,043 · SL 643 (train 737/428, val 160/111, test 146/104). 결정 D-008–D-015.
  - 검증: 누수(FS 이후 frame 제거 후 재계산) 3,204/3,204 동일 · 메인 독립 재계산 · QC 기준 train 재계산 일치 · split 대조 충돌 0 · bank 값 무작위 25개 독립 재계산.
  - 미검증 · 실패: Cole · Ohtani 미착수 · camera / count confound 점검 불가 · 과거 FML test 노출 미확인 · FS 규칙 수정안(B1) 불합격으로 미반영.
  - 위치: 로컬 프로젝트 `TimeSeriesProject_darvish_fmpt/` (`docs/handoff_fmpt_20261126_ko.md`, `data/delivery/yu_darvish_fmpt_v4b_final/`). commit · push 하지 않음.

## ② 결정한 내용과 남은 선택 — 맨 위(D-007 위)에 새 결정 8개 추가 (새 결정 기록 양식 사용)

| ID | 제목 | 결정자 · 날짜 |
|---|---|---|
| D-008 | Darvish 슬라이더 class = 원천 ST | 염준호 · 11/25 |
| D-009 | Darvish game_pk 확보 방법 (statsapi 날짜 매칭 + 3중 검증) | 염준호 · 11/25 |
| D-010 | 모든 영상 30fps · 전 시즌 단일 세트 | 염준호 · 11/25 |
| D-011 | split = 분할 담당 v2 (Development = train), 전처리 담당 대조 | 분할 담당 생성 · 염준호 수용 · 11/26 |
| D-012 | FS 품질: FS→BR* [60, 282.1] ms, train 만 · 구종 가림 · 성능 전 고정 | 염준호 · 11/25–26 |
| D-013 | BR* 범위 밖 투구 구제 → 메인 제외 · 민감도 | 염준호 · 11/25 |
| D-014 | BR* 정상 범위: train 경기 · 최소 SD 3프레임 | 염준호 · 11/26 |
| D-015 | FS 착지 확인: FS 시점 발목 높이 ≥ 0.10 메인 제외 | 염준호 · 11/26 |

- 각 결정은 양식의 9개 항목(질문 · 후보 · 입력 version · 사전 기준 · 결과 · 이유 · 불확실성 · 변경 대상 · 이전 결정과의 관계)으로 쓴다.
- D-008 은 D-007 의 "SL/ST 를 임의 합치지 않는다" 와의 관계를 명시: 원천 SL 0 · ST 1,618 근거, Darvish 한정, 다른 투수 일반화 금지.
- 팀 전체 결정이 아니라 **데이터 담당(사용자) 결정**임을 상태에 표시 (상태: 확정 — 데이터 담당 범위).

## ③ 코드 구현 현황과 인수인계 — 맨 위(11/24 절 위)에 새 절 1개

`## 최신 인수인계 · 2026-11-26 · 염준호 / Claude (Darvish FF–SL 데이터 · feature)` — 6. 다음 Agent 형식으로:
맡은 범위 / 끝난 것과 검증 수준 / 입력 · code · config · run version / 변경한 구현과 입출력 / 선택 방법 · 대안 · 근거 /
검증 명령 / 설계와 남은 차이(④ 요약) / 다음 담당자 입력 파일과 첫 명령 / 관련 log · 결정.
(11/24 · 11/17 절은 그대로 둔다)

## ④ Notion 원래 계획과 다른 점 (③ 안의 "설계와 남은 차이" 에 넣음)

| # | Notion 원문 | 실제 | 비고 |
|---|---|---|---|
| 1 | D-007: SL/ST 임의 통합 금지 | Darvish ST = SL (원천 SL 0) | D-008 로 근거 기록 |
| 2 | 설계: verified game_pk (pitch_uid–video_id–game_pk join) | Statcast join 없음 → statsapi 날짜 매칭 + 3중 검증, 데이터셋 원본에 기록 | D-009 |
| 3 | 실행 순서 T01 → T09 → T03/T02 → T04 | T04 bank 를 split 전에 생성 (투구 단위 계산 · fit 없음), QC 고정만 split 후 | 순서만 다름 |
| 4 | 설계 §2: split 비율 · 최소 game 수 임의로 정하지 않음 | 분할 담당 v2: 시즌 할당 15% · 15%, seed 고정. 데이터 계약 기본(시즌 중복 없음)의 실험 예외 | 분할 담당 결정, B5 |
| 5 | 설계 §2: camera / delivery / count 와 class 섞임 확인 | camera_view 전부 unknown, count 미연결 → 미완 (s1 구도 이상치 비율만) | B9 · 남은 일 |
| 6 | 설계 §2: 한 class 만 있는 game · fold 의 metric 규칙 사전 명시 | 메인 기준 두 구종 경기 train 98 · val 21 · test 25 → 분석 담당이 규칙 정해야 | B11 |
| 7 | 설계 §3: 원본 17관절 x/y/conf · timestamp · frame index ↔ 정제 12관절 연결 | 원본 17관절은 데이터셋 npz 그대로, 우리 결과는 12관절 + frame index · timestamp · mask (video_id · keypoint_file 로 연결) | 기록 |
| 8 | 입력 기본안: unsmoothed event pose | feature 는 평활화 전 좌표. 이벤트(PKH · FS · BR*) 검출과 QC(발목 높이)는 평활화 좌표 | 기록 |
| 9 | 설계 §4: BR* 는 proxy, 미래 의존성 기록 | BR* 이후 frame 은 QC 에만 사용, 모델 입력 금지 목록 · registry available_at 에 기록 | 일치 |
| 10 | T03: 과거 test 노출 정리 | 과거 FML test 경기 목록 미확보 → 중복 미확인 | 남은 일 |
| 11 | 주 투수는 FF/SL support · 품질로 정함 | Darvish 만 처리 (팀 주 투수 결정 아님) · Cole · Ohtani 미확인 | 남은 일 |
| 12 | (없음) FS 품질 세부 규칙 | FS→BR* 창 + 발목 높이 (D-012, D-015), 규칙 수정 시도 불합격 기록 | 새로 생김 |
| 13 | (없음) 메인 유지율 · 구종 구성 | bank 대비 53%, SL 40.0 → 38.1%, 60fps 가 더 많이 빠짐 | B3 · B10 |

## Notion 게시 완료 (2026-11-26 01:35, 사용자 승인)
- 추가만 함 (기존 블록 수정 · 삭제 없음): ① AI 작업 로그 새 행 `YJH-Claude-FMPT-DARVISH-20261126` ② 결정 D-015 … D-008 (D-007 위) ③ 인수인계 11/26 절 (11/24 절 위).
- 추가한 ID 전체: `docs/notion_added_ids_20261126.json` (되돌리기용, 58개). 방법: 팀 워크스페이스 로그인 브라우저, 기존 블록 바로 위에 삽입 후 다시 읽어 순서 · 내용 확인.
