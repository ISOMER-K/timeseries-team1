# 재분할(v3) 전처리 재실행 기록 — 2026-12-08 · 창민 (Claude Opus)

준호님 전처리 코드를 그대로 쓰고, **split 파일 · 정상 범위 경기 목록 · run 이름만** 바꿔 단계 4부터 다시 돌렸습니다.

## 왜
- 쿠에토 임시 split은 FF·SL 개수만 맞췄습니다. 그래서 SI가 시즌별로 어긋났습니다.
  - 예: 2016 SI 비율이 train 33%, test 57%였습니다.
- 다르빗슈 ST–SL은 FF·ST 기준 split v2를 썼습니다. 그래서 같은 시즌 세트의 ST 비율이 train 37%, test 48%로 달랐습니다.
- **새 기준**: 비교하는 구종 전부(쿠에토 FF·SL·SI / 다르빗슈 2019–23 ST·SL)로 층화했습니다.
  - 알고리즘은 split v2와 같습니다: 경기 단위, 시즌별 val·test 15%, 후보 10,000개.
  - 기준 문서: `analysis/rq3_modeling/reports/splits/SPLIT_CRITERIA.md` (sha256 e614066d…)
- train 경기가 바뀌면 단계 4의 정상 범위가 바뀝니다. 그래서 **단계 4 → 3 → FMPT 묶음**을 다시 만들었습니다.

## 쿠에토 (`fmpt_cueto_v3`)
- split `Johnny_Cueto_FF_SL_SI_game_stratified_v3`
  - 61경기가 다른 세트로 옮겨졌습니다.
  - 새 split 대상이 아닌 7경기는 임시 split 배정을 그대로 둡니다.
- run `johnny_cueto_fmpt_r3`
  - 단계 1·2는 r2 결과를 그대로 썼습니다. clean은 준호님이 12/08에 전달한 파일입니다.
  - 정상 범위는 v3 train 96경기로 계산했습니다.
- 이벤트(PKH·FS·BR*)는 r2와 완전히 같습니다. 단계 3 대상은 1,568에서 1,562로 바뀌었습니다.
- 메인 표본

| 비교 | v2 | v3 |
|---|---|---|
| FF–SL | 423 | 410 |
| FF–SI | 350 | 339 |
| SL–SI | 361 | 353 |

- 빠진 16구(FF 8 · SL 5 · SI 3)는 모두 `rescued_br_fail`입니다. 새 train 기준의 PKH→BR* 범위 밖이라 빠졌습니다. 새로 들어온 투구는 없습니다.
- v3 메인 표본의 세트별 개수 (train / val / test)

| 비교 | train | val | test |
|---|---|---|---|
| FF–SL | 142 · 149 | 26 · 31 | 30 · 32 |
| FF–SI | 142 · 96 | 26 · 27 | 30 · 18 |
| SL–SI | 149 · 96 | 31 · 27 | 32 · 18 |

## 다르빗슈 ST–SL (`fmpt_darvish_v11_st_vs_sl`)
- split `Yu_Darvish_ST_SL_game_stratified_v3`
  - 2019–23 ST·SL 대상 107경기를 다시 나눴고, 45경기가 다른 세트로 옮겨졌습니다.
  - 나머지 경기는 v2 배정을 그대로 둡니다. 과거 FML test 15경기는 계속 제외합니다.
- run `yu_darvish_fmpt_v11`
  - v9의 정상 범위는 v6 값으로 고정돼 있었습니다(fmpt_locked_stages). 이번에는 그 값 대신 **v3 train − FML 119경기로 다시 계산**했습니다.
  - 단계 1·2는 v9 결과를 그대로 썼습니다(clean 동일).
- 이벤트는 v9와 완전히 같습니다. 단계 3 대상 변화는 14구이고, 그중 ST/SL 2019–23은 6구입니다.
- 같은 시즌 메인(주 분석) 728구는 v10과 **완전히 같은 투구**입니다.
  - train 197 · 325 / val 40 · 61 / test 43 · 62 (ST · SL)

## 코드 변경 (작업 사본만, 원본 zip은 그대로)
- `config_*_r3.yaml`, `config_yu_darvish_fmpt_v11.yaml`: dataset.name과 `range_fit_games_file`만 바꿨습니다.
- `dummy/*_env.sh`: split, 정상 범위 경기, run 경로를 바꿨습니다.
- `fmpt_plan_contract_v11.py` 32구 왕복 점검
  - 원본 keypoint npz가 없으면 raw→clean을 n/a로 기록합니다.
  - clean→framewise와 framewise→bank는 32/32로 그대로 통과합니다.
  - 단계 1·2(clean)는 바뀌지 않았고, 이전 묶음에서 32/32를 확인했습니다.
- 다르빗슈: v8 묶음이 없어서 M0b_full 대조를 v10 ST–SL 묶음으로 했습니다.
  - `delivery_style_proxy`만 다릅니다. 정상 범위가 바뀐 영향입니다.
- 점검: 누수 L1·L2 동일, NaN 0, 구조 점검 모두 통과.

## 그대로인 것
- FS 상한 282.057 ms와 발목 0.10 기준
- 단계 1·2
- feature 정의와 C9·A8 행렬 형식
- 다르빗슈 FF–ST와 FF–SL 묶음(split v2와 FF–SL 재분할)
