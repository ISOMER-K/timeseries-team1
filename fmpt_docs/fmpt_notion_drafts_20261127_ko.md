# Notion 추가 초안 (2026-11-27) — 기존 블록은 수정하지 않고 위에 추가만

## 위치 1. [결정한 내용과 남은 선택] — 맨 위 D-019 위에 D-021 · D-020 (새 결정이 위로 오는 기존 순서대로)

### D-021 · Darvish 슬라이더 계열 두 비교: FF vs ST(sweeper) + FF vs SL(slider)
- 2026-11-27 · 결정자 팀 (염준호 전달) · 기록: 염준호 / Claude / YJH-Claude-FMPT-DARVISH-20261127
- 근거: Darvish 가 첫 분석이라 슬라이더 계열 둘 다 본다. SL(slider) 데이터 11/26 따로 추출 (후보 1,699 → 신원 검증 1,698 → 추출 1,642).
- D-008 정정: "Darvish 원천에 SL 0개" 는 기존 추출본(FF · ST · FC · SI 만 추출) 기준이었다. ST 를 SL class 로 쓰는 FF vs ST 는 그대로 유효. 결과 표기는 "FF vs ST (sweeper)" / "FF vs SL (slider)" 로 구분.
- 처리: 같은 전처리 · feature 파이프라인, v6/v8 에서 잠근 기준 그대로 (SL 을 보고 다시 맞추지 않음). FF 는 두 비교에서 같은 투구 · 같은 값 (확인).
- 표본: FF vs SL 메인 FF 950 · SL 458. 시즌 혼재 (SL 은 2019–23 만, FF 절반이 2016–17) → 메인 권장 `include_main_same_season` (FF 409 · SL 448), 민감도 `include_main_same_game` (FF 414 · SL 432).
- 위험: SL 만 따로 추출 (추출 품질 지표는 같은 시즌 FF 와 거의 같음, FS 미검출 +3.4%p). SL FS 영상 판독 (1인, 40): QC 로 뺀 SL 판독 가능 7개 전부 실제로 틀림, 메인 SL 7/9 만 ±2 frame 안 → FF vs SL 은 `include_sens_plant` 민감도도 같이.
- 변경 대상: 전달 yu_darvish_fmpt_v9_final (ff_vs_st = v8 그대로, ff_vs_sl 새로). 문서 docs/fmpt_sl_risks_20261127_ko.md.

### D-020 · 비교용 feature (v8): A안 feature · PKH→BR* 직전 통구간 · ST 표기
- 2026-11-26 밤 · 결정자 염준호 (팀 피드백 반영) · 기록: 염준호 / Claude
- A안 (A8) = 과거 FML RQ1 9개 − 손목 속도 8개. B안(C9)과 같은 좌표 · 구간 · 32점 · 같은 1,528 투구. 겹치는 feature 4개.
- 통구간 (PKH → BR* 직전, C9 · A8): FS QC 안 씀 → 표본 3,346. 구간 비교는 같은 투구 `include_both_windows` (1,526) 로. FS→BR 팔 동작이 들어가 "FS 시점" 해석 불가 → 비교 · 민감도용 (Notion 원 계획 PKH→FS 유지).
- ST 표기: `pitch_type_display` = "ST (sweeper; SL class)". v7 값은 하나도 안 바뀜 (파일 비교 확인).
- 선택지 줄이기 (제안 · 팀 확정 전): main = C9 + 선형 + PKH→FS. A/B 는 RQ1 validation 에서 미리 기록한 규칙으로 하나. DTW · 통구간 · affine 은 민감도 1회씩. test 는 한 번. docs/fmpt_variants_pruning_plan_20261126_ko.md.

## 위치 2. [코드 구현 현황과 인수인계] — 맨 위 11/26 18:45 절 위에 새 절

### 갱신 · 2026-11-27 15:40 · 염준호 / Claude — v8 비교용 feature · v9 FF vs SL(slider) 추가
- 결과 묶음 yu_darvish_fmpt_v9_final: ff_vs_st/ (= v8: v7 값 그대로 + A안 · 통구간 · ST 표기) · ff_vs_sl/ (새로, 같은 구조) · pitch_table_all.csv (FF · ST · SL 5,759). zip 3개 (결과 · 문서 · 코드 / 전처리 run · split / 전처리 clean).
- v8: A안 행렬 contract/matrices_A8_pkh_fs, 통구간 contract/matrices_{C9,A8}_pkh_br. 누수 0 · NaN 0 · 행렬 구조 OK.
- v9: SL 1,642 → 메인 458. 단계 1 · 4 를 고정 기준으로 실행 (preprocessing/fmpt_locked_stages.py) → FF · ST 의 선별 · 이벤트 · pose · feature · 행렬이 v6/v8 과 완전히 같음.
- 위험 2가지 (시즌 혼재 · SL 만 따로 추출) 와 SL FS 판독 결과: docs/fmpt_sl_risks_20261127_ko.md.
- 인수인계: docs/handoff_fmpt_darvish_v9_ko.md · _ai_en.md, 브리핑 docs/briefing_fmpt_darvish_v9_team_ko.md.
- 남은 것: 선택지 줄이기 기준 팀 확정 (RQ1 전), split 담당 SL 층화 여부 확인, Cole · Ohtani (데이터 위치 필요), Drive 링크.

## 위치 3. [AI 작업 로그] DB 새 행
- 기록: 염준호 · Claude · Darvish v8 – v9 (A안 · 통구간 · ST 표기 · FF vs SL 추가 · SL FS 판독)
- 날짜 2026-11-27 · 작업 ID YJH-Claude-FMPT-DARVISH-20261127 · 상태 완료 · 검증 실행 검증 · 소유 팀원 염준호 · 작성자·Agent 염준호의 Claude · Agent Claude · 관련 문서 (설계 · 결정 · 인수인계 페이지)
- 다음 행동: 선택지 줄이기 기준을 RQ1 전에 확정 · FF vs SL 은 같은 시즌 세트를 메인으로 · zip 을 Drive 에 올린 뒤 링크 기록
- 본문 bullet: 위 위치 2 의 bullet 과 같은 내용 (짧게)
