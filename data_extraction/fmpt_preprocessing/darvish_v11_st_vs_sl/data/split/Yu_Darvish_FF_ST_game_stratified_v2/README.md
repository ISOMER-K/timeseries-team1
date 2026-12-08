# 다르빗슈 FF/ST 경기 단위 층화 분할 v2

## 목적과 범위

사용자가 요청한 시즌·구종 비율을 고려한 경기 단위 분할이다. 같은 시즌의 서로 다른 경기가 여러 세트에 들어간다. 따라서 시즌 중복을 허용하지 않는 데이터 계약의 기본 평가와 구별되는 **명시적 실험 예외**다. 같은 시기의 다른 경기에 대한 평가에 적합하며, 미래 시즌 일반화를 측정하지 않는다. 연도별 평가용 v1은 별도 보존한다.

첨부 `darvish_pitch_list_for_split.zip`에서 `bank_included=True` 투구가 하나 이상인 182경기, bank 포함 투구 3,232개를 대상으로 했다. 경기 전체가 한 세트에만 들어간다. Development는 **train만**이다. `include_main_provisional`, FS 조기 검출 및 기타 QC 값으로 투구를 제외하지 않았다. FS 기준은 train만 보고 정하고, validation과 test를 평가에 이용한다.

| 세트 | 경기 | bank 투구 | FF | SL 분석 클래스 |
|---|---:|---:|---:|---:|
| train / Development | 128 | 2,264 | 1,375 | 889 |
| validation | 27 | 486 | 288 | 198 |
| test | 27 | 482 | 280 | 202 |

## 배정 방식

- 각 시즌에서 validation과 test의 경기 수를 전체 경기 중 약 15%씩 정했다. 각 시즌 할당량은 전체 182경기에 대한 비율의 바닥값과 최대 나머지 방식으로 고정해 각각 27경기다. Train은 나머지 128경기다.
- 고정 seed `20261126`으로 10,000개 후보를 생성했다. 시즌별·세트별 FF/SL bank 포함 투구 수를 해당 시즌의 목표치에 가깝게 하고, 전체 세트의 FF/SL 수도 목표치에 가깝게 하는 점수의 최솟값을 선택했다. 모델 점수, 입력 feature, FS나 잠정 QC 상태는 사용하지 않았다. 점수와 재현 코드는 `split_summary_v2.json`과 `build_split.py`에 있다.
- 2018년은 validation과 test에 각각 1경기다. 일부 시즌별 비교는 표본이 적어 해석에 주의한다. 구종 라벨 분포를 이용한 층화는 각 split의 라벨 분포를 맞추기 위한 것이며, 모델 feature 선택이나 성능에 근거하지 않는다.

## 원본 분류와 제한

- `pitch_type_raw`는 원본 `FF`/`ST`를 유지한다. 첨부의 분석 규약에 따라 `pitch_class=SL`은 원본 `ST`에 대응한다. 원본 SL 투구를 새로 추출한 것은 아니다. 과거 ST 라벨의 분류 체계는 별도로 검토해야 한다.
- `game_pk`는 첨부 목록에서 제공한 값이다. 목록이 주장하는 MLB 검증은 이 작업에서 독립적으로 재검증하지 않았다. 로컬 manifest와 투구 ID·날짜·원본 구종, 첨부 경기별 투구 수는 대조했다.
- 과거 FML test 경기 목록은 찾지 못해 기존 holdout과의 중복은 확인하지 못했다. 따라서 기존 FML에 독립적인 test라고 주장할 수 없다.
- 단일 투수 분할이라 unseen-pitcher 평가는 아니다. 첨부에 따르면 원본 FPS는 2016–2017과 2018–2023으로 시즌과 결부돼 있으므로 잔여 카메라·시간 변화의 영향을 살펴야 한다.
- 이 파일은 membership 및 분석 라벨 목록이다. ID, 구종 라벨과 사후 정보가 pre-release 모델 입력에 들어가지 않도록 별도 allowlist와 시간 경계 검증이 필요하다.

## 산출물

- `game_assignment_v2.csv`: 182경기와 split.
- `split_manifest_v2.csv`: 이 182경기의 전체 투구 배정. bank 미포함 투구도 표시한다.
- `train_manifest_v2.csv`, `validation_manifest_v2.csv`, `test_manifest_v2.csv`: 각 split의 bank 포함 투구만.
- `unassigned_no_bank_pitch_v2.csv`: bank 포함 투구가 없는 1경기의 미배정 투구.
- `season_pitch_support_v2.csv`: 시즌·split·구종별 경기와 투구 수.
- `split_summary_v2.json`: 입력 해시, seed, 후보 수와 통계. `build_split.py`: 재현 코드.

원본 NPZ, detections, source snapshots, 원본 manifest 및 v1 분할은 변경하지 않았다.
