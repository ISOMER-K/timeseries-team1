# 재실행 기록 (ff_st)

- 2026-12-01T14:00:21Z 첫 test 실행이 phase curve 단계에서 FileNotFoundError로 중단됐다.
  - 원인: run_game_norm.raw()가 C9 bank의 manifest 위치(contract/representation_manifest.json)를 몰랐다.
- 중단 시점까지 결과는 출력·저장되지 않았다 (test 폴더에는 STARTED만 있었다). 따라서 test 결과를 본 적이 없다.
- 조치: raw()가 C9 manifest 위치로 대체하도록 고쳤다 (모델과 설정은 바꾸지 않았다). STARTED를 지우고 같은 lock으로 1회 재실행했다.
