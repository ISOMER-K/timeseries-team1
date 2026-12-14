# 새 split 결과 (2026-12-07)

규칙: `SPLIT_CRITERIA.md` (sha256 e614066d…). 코드: `analysis/rq3_modeling/splits/build_split.py`. 각 폴더에 `game_assignment.csv`, `pitch_manifest.csv`, 시즌×구종 개수표(new · old), `split_summary.json`.

## 쿠에토 `cueto_v2_ff_sl_si` (FF · SL · SI 함께 층화, 131경기 → 91 / 20 / 20)
| 비교 | train | val | test | (임시 split test) |
|---|---|---|---|---|
| FF vs SL | 146 · 151 | 29 · 32 | 31 · 34 | 31 · 32 |
| FF vs SI | 146 · 96 | 29 · 27 | 31 · 21 | 31 · 26 |
| SL vs SI | 151 · 96 | 32 · 27 | 34 · 21 | 32 · 26 |

- 임시 split에서 가장 어긋났던 2016 SI 비율은 train 33% / test **57%** 였다. 새 split에서는 train 38% / test **29%** 로 줄었다.
- 2020 SI test는 0개에서 2개가 됐다.
- 61경기가 다른 세트로 옮겨졌다.

## 다르빗슈 ST–SL `darvish_v10_st_sl` (2019–23, 107경기 → 75 / 16 / 16)
| | train | val | test |
|---|---|---|---|
| 새 split (ST · SL) | 197 · 325 | 40 · 61 | 43 · 62 |
| 기존 v2 | 178 · 307 | 48 · 82 | 54 · 59 |

- ST 비율 (train / val / test)
  - 기존 v2: 37% / 37% / **48%** (test만 ST가 많았다)
  - 새 split: 38% / 40% / 41%
- 2019 SL 비율 (train / test)
  - 기존 v2: 68% / **36%**
  - 새 split: 68% / **48%**
  - 줄었지만 차이가 남아 있다. 경기 단위로 나누는 한계 때문이다. 2019년 test는 29구뿐이다.
- 2020 test는 2구뿐이다(SL 2). 시즌 할당이 1경기라서 생긴 일이다.
- 45경기가 다른 세트로 옮겨졌다.

## 남은 점
- 두 투수 모두 test가 작다(쿠에토 52–65, ST–SL 105). 모든 결과는 경기 단위 bootstrap 신뢰구간과 함께 보고한다.
- 시즌에 남은 어긋남은 경기 단위 정규화로 일부를 흡수한다. 시즌만으로 맞히는 기준선도 같이 보고한다.
- 전처리 쪽(준호님)은 이 `game_assignment.csv`를 받아 **단계 4부터 다시 돌려야 한다.** 정상 범위가 train 경기 기준이기 때문이다.
