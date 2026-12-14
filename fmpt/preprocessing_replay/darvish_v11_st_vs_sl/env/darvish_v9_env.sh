# v11 (2026-12-08, 창민): darvish_v9_env.sh 복사 + ST–SL 재분할 v3 · run yu_darvish_fmpt_v11 (정상 범위 v3 train 재계산)
export FMPT_MANIFEST=data/raw/manifest_ids_ffstsl_v9.csv
export FMPT_PICKLEBOT=data/raw/picklebot_darvish_rows_ffsl_v9.csv
export FMPT_RAW_DIR=data/raw
export FMPT_SPLIT=data/split/Yu_Darvish_ST_SL_game_stratified_v3/game_assignment_v3.csv
export FMPT_SPLIT_MANIFEST=data/split/Yu_Darvish_ST_SL_game_stratified_v3/split_manifest_v3.csv
export FMPT_PITCHER_ID=506433 FMPT_PITCHER_NAME="Yu Darvish"
export FMPT_EXPO_FILE=fml_prior_test_games_darvish.csv
export FMPT_DATASET_DESC="mlb_pitch_dataset_v2_yu_darvish_ff_st_fc_si_20261123 (FF·ST·SI·FC) + mlb_pitch_dataset_v2_yu_darvish_sl_20261126 (SL, 따로 추출 · 같은 모델/설정); game_pk filled 2026-11-25"
RUN=yu_darvish_fmpt_v11; CFG=preprocessing/config_yu_darvish_fmpt_v11.yaml
FEED=data/raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv
SCD=data/split_check/stratified_v3_minus_fmltest; DEV=$SCD/development_games.csv; EXCL=$SCD/excluded_prior_test_games.csv
V8=data/delivery/yu_darvish_fmpt_v10_st_vs_sl   # v8 묶음이 없어 v10 ST–SL 묶음과 M0b_full 대조 (구종 무관 열)
