# Yu Darvish FF/ST 경기 단위 분할 v1

## 대상과 배정

첨부 `darvish_pitch_list_for_split.zip`의 `pitch_list.csv`에서 `bank_included=True`인 3,232투구가 포함된 182경기를 대상으로 한다. 경기 전체를 같은 split에 배정하며, 시즌도 겹치지 않게 시간순으로 구분한다. 유일한 투수는 다르빗슈이므로 단일 투수의 미래 시즌 평가이며 unseen-pitcher 평가는 아니다.

| split | 기간 | 경기 | bank 투구 | FF | SL 분석 클래스 |
|---|---|---:|---:|---:|---:|
| train (Development) | 2016–2021 | 128 | 2,409 | 1,459 | 950 |
| validation | 2022 | 30 | 504 | 334 | 170 |
| test | 2023 | 24 | 319 | 150 | 169 |

FS 조기 검출 기준의 개발과 고정은 train만 사용한다. `include_main_provisional`이나 조기 검출 QC 결과를 분할 및 표본 선택에 사용하지 않았다. validation은 개발한 기준과 모델의 검증에, test는 기준과 모델을 고정한 뒤 최종 평가에 사용한다.

## 레이블과 주의점

- `pitch_type_raw`는 원본 `FF`/`ST`를 유지한다. 첨부의 분석 규약에 따라 `pitch_class=SL`은 원본 `ST`에 대응하는 분석용 클래스다. 원본 `SL`이 추출됐다는 뜻이 아니다. 과거 ST 라벨의 분류 체계는 별도 검토가 필요하다.
- `game_pk`는 첨부 목록이 제공한 값이다. 첨부의 MLB 검증 주장은 독립적으로 재검증하지 않았다. 로컬 manifest의 ID·날짜·원본 구종 및 첨부 경기별 집계와 일치함을 확인했다.
- 데이터 계약의 시즌 중복 금지와 미래 시즌 평가를 위해 시즌 전체를 나눴다. 따라서 각 세트에 같은 시즌을 층화할 수 없으며, 구종 비율과 시즌 변화가 섞인다. 첨부에 따르면 원본 FPS도 2016–2017과 2018–2023으로 시즌에 완전히 결부되어 있어 FPS 효과와 시즌 효과가 혼재할 수 있다. `season_pitch_support_v1.csv`를 보고 해석한다.
- 기존 FML test 경기 목록은 이 작업공간에서 확인하지 못했다. 별도의 기존 holdout과 겹치는지 검증되지 않았으므로 기존 FML에 완전히 독립적인 test라고 주장할 수 없다.
- 이 파일은 모델 입력 행렬이 아니라 membership 및 분석 라벨 목록이다. 투구 ID, split, 구종 라벨, 사후 정보가 입력 feature로 유입되지 않도록 별도의 allowlist를 적용해야 한다. 데이터 계약에 따라 릴리스 이전 시점과 QC 검증 없이 pre-release-ready 데이터로 간주하지 않는다.

## 파일

- `game_assignment_v1.csv`: bank 대상 투구가 있는 182경기와 split.
- `split_manifest_v1.csv`: 182경기에 속하는 투구 전체의 배정표. `bank_included`가 False인 행도 유지한다.
- `train_manifest_v1.csv`, `validation_manifest_v1.csv`, `test_manifest_v1.csv`: 각 split의 `bank_included=True`인 투구만 포함한다.
- `unassigned_no_bank_pitch_v1.csv`: bank 투구가 없는 경기 1개의 투구. split 미배정.
- `season_pitch_support_v1.csv`: 시즌과 구종별 bank 투구·경기 수.
- `split_summary_v1.json`: 입력 SHA-256과 요약. `build_split.py`는 생성 방법이다.

원본 NPZ·detections·source snapshots 및 manifest는 수정하지 않았다.
