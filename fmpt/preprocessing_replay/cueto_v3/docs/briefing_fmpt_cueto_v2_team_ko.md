# 팀 브리핑 — Johnny Cueto FMPT v2: FF vs SL · FF vs SI · SL vs SI (2026-12-07)

- 결과: `data/delivery/johnny_cueto_fmpt_v2/` — 비교별 폴더 3개 (`ff_vs_sl` · `ff_vs_si` · `sl_vs_si`), README_ko.md 부터.
  Darvish v9 와 같은 파이프라인 · 같은 파일 형식. `ff_vs_sl` 은 v1 과 파일까지 같음.
- **메인**: FF vs SL 206 · 217 (128경기) / FF vs SI 206 · 144 (121경기) / SL vs SI 217 · 144 (122경기).
  test 가 구종당 26–32 개로 작음 → 성능 비교는 보수적으로.
- **y 는 `uid_order.csv` 의 `class_id`** — 비교마다 0/1 이 다름 (FF 0 · SL 1 / FF 0 · SI 1 / SL 0 · SI 1).
- 같은 구종은 세 비교에서 완전히 같음 (split · 제외 · feature 값). 바뀌는 건 상대 구종뿐.
- **split 은 임시** (Darvish v2 규칙으로 전처리 쪽이 만듦, 창민님 확인 전). SI 는 균형 계산에 안 들어갔지만 91 / 27 / 26 으로 고르게 나뉨.
  새 split 이 오면 단계 4 부터 다시 돌림 (스크립트 있음).
- **FS 조기 제외 비율이 구종마다 다름**: FF 46% · SI 38% · SL 35% (FS 상한 282 ms 고정 영향) → 결과 해석 때 주의.
- **SI 는 우타자 상대 67%** (FF · SL 46–48%) → 경기 상황(M0b) 해석 · 층화 때 고려.
- 세 구종 모두 전 시즌에 있음 (Darvish SL 의 "FF 만 있는 시즌" 문제 없음). 30 fps 비율 FF 46% · SI 44% · SL 29%.
- 시계열 입력은 M4 · M5 (PKH→FS 32점 진행 비율 축). M1–M3 는 시점 값 · 변화량, U 는 순서 없는 요약.
- 그대로 남은 문제: 추출 40% (영상 403, 재추출 시 처음부터 다시) · PKH 미검출 16% · 과거 FML 노출 목록 없음 · FS 영상 판독 안 함.
