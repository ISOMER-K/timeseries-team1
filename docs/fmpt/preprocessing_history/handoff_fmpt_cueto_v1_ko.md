# 인수인계 — Johnny Cueto FMPT v1 (전처리 담당 염준호, 2026-11-30)

결과 묶음: `data/delivery/johnny_cueto_fmpt_v1/` (README_ko.md 부터). 구조 · 파일 이름 · 열은 Darvish v9 `ff_vs_sl/` 와 같다.
Darvish 인수인계 (`docs/handoff_fmpt_darvish_v9_ko.md`) 의 공통 설명 (feature 정의, 행렬, QC 규칙, 읽는 법) 은 그대로 적용.

## 1. 실행 순서 (재현)
1. 입력: 추출본 `쿠에토/johnny_cueto/full_v1` → keypoint `data/raw_cueto/keypoints/` (2,036), manifest `data/raw_cueto/manifest_ids_cueto_v1.csv`
   (원본 manifest + game_id · keypoint_file 상대 경로 · raw_sha256 · source_dataset).
2. r1 (split 전): `config_johnny_cueto_fmpt_r1.yaml` — 정상 범위 전체 경기. `run_pipeline.py --only 1 2 4 3` → bank `fmpt_c9_r1` (`--types FF,SL --class-map FF:FF,SL:SL`).
3. 임시 split: `fmpt_build_split_provisional.py <r1 bank> <manifest> data/split/Johnny_Cueto_FF_SL_game_stratified_provisional_v1 ...` (Darvish v2 규칙).
4. r2 (본): `config_johnny_cueto_fmpt_r2.yaml` — 정상 범위 = 임시 split train 89경기. 같은 단계 → bank `fmpt_c9_v1`.
5. FS 규칙: `fmpt_fs_rule.py --method fixed --fixed-ms 282.057 --lower-ms 60 --max-ankle-height 0.10` (Darvish lock 값). 같은 절차(robust) 결과는 `qc/fs_rule_robust_alternative/`.
6. 경기 상황: `fmpt_pbp_to_pitch_feed.py <mlb_feed 폴더> data/raw_cueto/meta/cueto_statsapi_pitch_feed.csv 456501` → PickleBot 형식 `cueto_context_rows.csv`.
7. 전달 묶음: 환경변수 `dummy/cueto_env.sh` (FMPT_CMAP=FF:FF,SL:SL 등) 를 읽고 `fmpt_delivery_package_v10.py` (pass1) → `fmpt_contract_extras_v10.py` → `fmpt_plan_contract_prep.py` →
   `fmpt_delivery_package_v10.py ... extra_exclusions.csv` → `fmpt_contract_extras_v10.py` → `fmpt_alignment_compare.py` → `fmpt_plan_contract_v10.py` → `fmpt_feature_qc.py` → `fmpt_context_confound.py` →
   `fmpt_v10_assemble_basic.py` → `fmpt_variants.py` → `fmpt_v9_finalize.py`.
   `_v10` 복사본은 투수 · 경로 문구를 환경변수로 바꾼 것 (기본값은 Darvish 와 같음, 원본 코드는 안 고침).

## 2. Darvish 와 다르게 한 것 (팀이 꼭 알아야 할 것)
| 항목 | Darvish | Cueto | 이유 / 확인 필요 |
|---|---|---|---|
| 비교 쌍 | FF vs ST · FF vs SL | FF vs SL | Cueto 는 진짜 slider |
| split | 창민 split v2 | **전처리 쪽 임시 split** (같은 규칙) | split 담당 확인 필요 |
| 과거 FML test 제외 | 15경기 제외 | **없음 (확인 안 됨)** | Cueto 의 FML 사용 여부 확인 |
| FS→BR* 상한 | train robust 282.057 ms | **Darvish 값 282.057 ms 고정** | 같은 절차면 645 ms (train 42% 가 300 ms 초과 → 틀린 FS 통과). 팀 확인 필요 |
| FS 조기 제외 구종 차이 | 작음 | **train FF 47% vs SL 37%** | confound 주의 문구 기준(0.05) 초과 |
| PKH 미검출 | 0.5% | **16%** (no_leg_lift 310) | quick pitch 등 다양한 동작 |
| FS 영상 판독 | 함 (95%) | **안 함** | 특히 필요 |
| 경기 상황 출처 | statsapi feed/live | 추출 쪽 PBP snapshot | 형식만 다름 |
| 추출 | FF/ST 4,061 거의 전부 | **40% (2,036/5,069)** | 403 다운로드 실패 → 재추출 요청 |

## 3. 표본
메인 FF 206 · SL 217 (128경기, 두 구종 77). train 139/150 · validation 36/35 · test 31/32. 통구간 C9 909 (FF 510 · SL 399).
시즌별 메인: FF 2016 50 · 2017 44 · 2018 6 · 2019 10 · 2020 25 · 2021 36 · 2022 24 · 2023 11 / SL 27 · 37 · 17 · 11 · 18 · 52 · 34 · 21.

## 4. 남은 것
- 추출 담당: 403 실패 재추출 (Cueto 3,013 · Samardzija 4,352 전부). 재추출되면 1번부터 다시.
- split 담당: 임시 split 확인 또는 새 split.
- 팀: FS 상한 결정 확인, Cueto FML 사용 여부, FS 영상 판독 여부.
