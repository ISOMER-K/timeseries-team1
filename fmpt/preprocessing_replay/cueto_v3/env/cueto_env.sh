# r3 (2026-12-08, 창민): cueto_env.sh + 재분할 v3
export FMPT_CMAP="FF:FF,SL:SL"
export FMPT_MANIFEST=data/raw_cueto/manifest_ids_cueto_v1.csv
export FMPT_PICKLEBOT=data/raw_cueto/meta/cueto_context_rows.csv
export FMPT_RAW_DIR=data/raw_cueto
export FMPT_SPLIT=data/split/Johnny_Cueto_FF_SL_SI_game_stratified_v3/game_assignment_v3.csv
export FMPT_SPLIT_MANIFEST=data/split/Johnny_Cueto_FF_SL_SI_game_stratified_v3/split_manifest_v3.csv
export FMPT_LINK_AUDIT=data/none/link_audit.csv
export FMPT_PITCHER_ID=456501 FMPT_PITCHER_NAME="Johnny Cueto"
export FMPT_EXPO_FILE=excluded_prior_test_games.csv
export FMPT_IDENTITY_DESC="extraction-side exact join (catalog · candidate · raw manifest game_pk, MLB PBP pitch type) + MLB PBP snapshot playId exact match (pitcher 456501)"
export FMPT_GAMEVERIFY_DESC="game_pk from extraction catalog (exact join, 0 mismatches) + playId found in that game's MLB PBP snapshot"
export FMPT_EXPO_DESC="no prior FML test list for Cueto (not confirmed)"
export FMPT_DATASET_DESC="mlb_pitch_dataset_v2_pitch_tipping_20261126/johnny_cueto/full_v1 (user PC 쿠에토 folder; 2,036/5,069 extracted, 3,013 video-download 403)"
export FMPT_ENDPOINTS="MLB PBP snapshots preserved by extraction (source_snapshots/mlb_feed/game_<pk>.json, allPlays)"
export FMPT_RETRIEVED="2026-11-26 (extraction run), parsed 2026-11-30"
D=data/delivery/johnny_cueto_fmpt_v1; B=data/features_fmpt/johnny_cueto_fmpt_r3/fmpt_c9_v1; CFG=preprocessing/config_johnny_cueto_fmpt_r3.yaml
FEED=data/raw_cueto/meta/cueto_statsapi_pitch_feed.csv; DEV=data/split/Johnny_Cueto_FF_SL_SI_game_stratified_v3/development_games.csv
EXCL=data/raw_cueto/meta/excluded_prior_test_games_none.csv
