창민님, 전처리 담당 준호입니다. split v2 관련해서 한 가지 반영한 게 있어 공유드립니다.

- 과거 RQ3 FML test 에 쓰였던 Darvish 15경기가 이번 split v2 에 들어가 있었습니다 (train 10 · validation 2 · test 2 [565131, 566051] · split 밖 1 [529792]).
  출처: 저장소 `cm` 브랜치 `ff6a1f8` 의 `test_predictions_target_free.csv`. 목록은 `excluded_prior_test_games.csv`.
- Cole 때 선례(`prior_test_exposed_games.csv`, 새 split 전에 코호트에서 제거)를 따라 이 15경기(245투구)를 코호트에서 뺐습니다.
- 나머지 경기의 split v2 배정은 그대로 두었습니다. 그래서 지금은 train 118 · validation 25 · test 25 경기입니다.
  QC 기준은 남은 train 118경기로 다시 계산해서 고정했고, 값은 이전과 같습니다 (FS→BR* 60–282.1 ms).
- 결과 묶음: `yu_darvish_fmpt_v5_final/` (README_ko.md 부터). 메인 FF 968 · SL 587.

부탁드릴 것: 비율을 다시 맞추고 싶으시면 15경기를 뺀 목록으로 `build_split.py` 를 다시 돌려 새 `game_assignment` 를 주세요.
그러면 같은 스크립트로 바로 다시 계산해 드립니다. 지금 배정 그대로 쓰셔도 괜찮으면 v5 를 그대로 쓰면 됩니다.
