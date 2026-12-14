#!/usr/bin/env bash
# Darvish FMPT v11 (2026-12-07) — v9 run(yu_darvish_fmpt_v9) 위에서 다른 구종 비교 하나를 v9 FF vs SL 과 같은 순서로 끝까지 돌린다.
# 사용법: bash fmpt/preprocessing/fmpt_v11_run_darvish.sh <C0> <C1> <bank_version> <delivery_name>
#   예) bash fmpt/preprocessing/fmpt_v11_run_darvish.sh ST SL fmpt_c9_stsl_v1 yu_darvish_fmpt_v10_st_vs_sl
# 기준: split v2 − 과거 FML test 15경기, 정상 범위 = run v9 그대로 (train 118경기), FS [60, 282.057] ms · 발목 < 0.10 (v6 잠근 값, 다시 맞추지 않음).
set -euo pipefail
cd "$(dirname "$0")/../.."
source fmpt/env/darvish_v9_env.sh
C0=$1; C1=$2; BV=$3; OUTN=$4
export FMPT_CMAP="$C0:$C0,$C1:$C1" FMPT_CLASSES="$C0,$C1"
B=data/features_fmpt/$RUN/$BV; D=data/delivery/$OUTN; P1=${OUTN}_pass1; PREP=data/qc/contract_${OUTN#yu_darvish_fmpt_}
py() { python3 "$@"; }
py fmpt/preprocessing/fmpt_feature_bank.py $CFG --types $C0,$C1 --class-map $C0:$C0,$C1:$C1 --version $BV
py fmpt/preprocessing/fmpt_fs_rule.py --bank $B/fmpt_c9_scalar.csv --train $DEV --method fixed --fixed-ms 282.057 --lower-ms 60 --max-ankle-height 0.10
python3 - "$B/fs_rule_locked.json" <<'PY'
import json, sys; p = sys.argv[1]; d = json.load(open(p)); d["locked_source"] = "data/features_fmpt/yu_darvish_fmpt_v6/fmpt_c9_v2/fs_rule_locked.json"; json.dump(d, open(p, "w"), indent=1, ensure_ascii=False)
PY
py fmpt/preprocessing/fmpt_delivery_package_v11.py $RUN $BV $FMPT_SPLIT $P1 $EXCL
py fmpt/preprocessing/fmpt_contract_extras_v11.py $CFG $B data/delivery/$P1
py fmpt/preprocessing/fmpt_plan_contract_prep.py data/delivery/$P1 $DEV $FEED $PREP
py fmpt/preprocessing/fmpt_delivery_package_v11.py $RUN $BV $FMPT_SPLIT $OUTN $EXCL $PREP/extra_exclusions.csv
py fmpt/preprocessing/fmpt_contract_extras_v11.py $CFG $B $D
cp $V8/fml_prior_test_games_darvish.csv $D/; cp $V8/features/fmpt_c9_registry_extras.csv $D/features/
py fmpt/preprocessing/fmpt_alignment_compare.py $D $DEV
py fmpt/preprocessing/fmpt_plan_contract_v11.py $CFG $B $D $FEED $PREP
py fmpt/preprocessing/fmpt_feature_qc.py $B $DEV $D/features/model_input_allowlist.csv $D/qc
TMPC=$(mktemp -d)
py fmpt/preprocessing/fmpt_context_confound_v11.py $D/pitch_table.csv $FMPT_PICKLEBOT data/runs/$RUN/s3_summary.csv $TMPC
mv $TMPC/pitch_context_M0b.csv $D/features/; mv $TMPC/class_mix_by_factor.csv $TMPC/confound_report.txt $D/qc/; rmdir $TMPC
py fmpt/preprocessing/fmpt_v11_assemble_darvish.py $D $V8 $FEED $FMPT_MANIFEST $SCD
py fmpt/preprocessing/fmpt_variants_v11.py $CFG $D $D $DEV
py fmpt/preprocessing/fmpt_v11_finalize.py $D
sed -e "1s/.*/\"\"\"FMPT 공통 feature 읽는 법 — Darvish $C0 vs $C1 묶음 (v9 와 같은 형식) (실행 지침 T04: \"포맷을 달리하면 reader 와 작은 사용 예시 제공\")./" \
    -e "s/y (FF=0, SL class=1 — 이 묶음에서는 SL slider)/y ($C0=0, $C1=1)/" -e "s/· SL 비율/· $C1 비율/" \
    data/delivery/yu_darvish_fmpt_v9_final/ff_vs_sl/contract/reader_example.py > $D/contract/reader_example.py
echo "DONE $OUTN"
