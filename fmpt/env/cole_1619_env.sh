export FMPT_CMAP="FF:FF,SI:SI" FMPT_CLASSES="FF,SI"
export FMPT_MANIFEST=data/raw_cole/manifest_ids_cole_v1_2016_19.csv
export FMPT_PICKLEBOT=data/raw_cole/meta/cole_context_rows.csv
export FMPT_RAW_DIR=data/raw_cole
export FMPT_SPLIT=data/split/Gerrit_Cole_FF_SI_2016_19_game_stratified_provisional_v1/game_assignment_provisional.csv
export FMPT_SPLIT_MANIFEST=data/split/Gerrit_Cole_FF_SI_2016_19_game_stratified_provisional_v1/split_manifest_provisional.csv
export FMPT_LINK_AUDIT=data/none/link_audit.csv
export FMPT_PITCHER_ID=543037 FMPT_PITCHER_NAME="Gerrit Cole"
export FMPT_EXPO_FILE=excluded_prior_test_games.csv
export FMPT_IDENTITY_DESC="extraction raw manifest game_pk · at_bat · pitch_number + MLB PBP snapshot playId exact match (pitcher 543037), pitch type 6131/6131 agree"
export FMPT_GAMEVERIFY_DESC="game_pk from extraction manifest (0 mismatches) + playId found in that game's MLB PBP snapshot"
export FMPT_EXPO_DESC="prior FML test games not excluded (user decision 12/7: different target, no leakage path)"
export FMPT_DATASET_DESC="mlb_pitch_dataset_v2_gerrit_cole_ff_si_20261104_gpu (user PC 게릿 콜 folder), seasons 2016–19 only (FF 2,906 · SI 499)"
export FMPT_ENDPOINTS="MLB PBP snapshots preserved by extraction (source_snapshots/mlb_feed/game_<pk>.json, allPlays)"
export FMPT_RETRIEVED="2026-11-04 (extraction run), parsed 2026-12-07"
CFG=fmpt/preprocessing/config_gerrit_cole_fmpt_1619_r2.yaml
FEED=data/raw_cole/meta/cole_statsapi_pitch_feed.csv; DEV=data/split/Gerrit_Cole_FF_SI_2016_19_game_stratified_provisional_v1/development_games.csv
EXCL=data/raw_cole/meta/excluded_prior_test_games_none.csv
