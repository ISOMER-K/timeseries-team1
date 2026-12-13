# 팀 브리핑 — Johnny Cueto FF vs SL(slider) 공통 데이터 v1 (2026-11-30)

- Darvish 와 같은 파이프라인 · 같은 구조로 넘김: `data/delivery/johnny_cueto_fmpt_v1/` (README_ko.md 부터).
- **메인 FF 206 · SL 217** (128경기). validation 36/35 · test 31/32 로 작음 → 성능 · 선택지 비교는 보수적으로.
- **추출이 40% 만 됨** (영상 다운로드 403). 재추출되면 전처리부터 다시 → 숫자 · split 바뀜. (Samardzija 는 추출 0건)
- **split 은 임시**: Darvish split v2 와 같은 규칙으로 전처리 쪽에서 만듦. 창민님 확인 필요.
- **FS 상한을 Darvish 값(282 ms) 으로 고정**: 같은 절차면 645 ms 가 나오는데, Cueto 는 FS 가 일찍 잡힌 투구가 많아(train 42% 가 300 ms 초과) 틀린 FS 를 통과시킴.
  그 결과 FS 조기 제외가 FF 47% vs SL 37% 로 구종 차이 → 결과 해석 때 주의. 같은 절차 버전은 `qc/fs_rule_robust_alternative/`.
- **PKH(다리 들기) 미검출 16%** — Cueto 의 quick pitch 등 다양한 동작. delivery 근사도 quick 비중이 큼 → RQ3 delivery 분석에 중요.
- 과거 FML 사용 여부 미확인 (제외 경기 없음), FS 영상 판독 안 함.
- FF · SL 같은 날 같은 설정으로 추출 → Darvish SL 같은 "따로 추출" 문제 없음.
