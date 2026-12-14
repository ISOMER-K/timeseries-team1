#!/usr/bin/env bash
# Gerrit Cole FMPT 2016–19 (2026-12-07) — fmpt_v11_run_cole.sh 복사. 환경 env/cole_1619_env.sh, run gerrit_cole_fmpt_1619_r2.
# 사용법: bash fmpt/preprocessing/fmpt_v11_run_comparison.sh <C0> <C1> <bank_version> <delivery_name> [build_bank=1]
#   예) bash fmpt/preprocessing/fmpt_v11_run_comparison.sh FF SI fmpt_c9_ffsi_v1 johnny_cueto_fmpt_v2_ff_vs_si
# 입력·규칙은 v1 과 같음: run johnny_cueto_fmpt_r2 (s1·s2·s4·s3 는 모든 구종 처리됨), 임시 split, FS 상한 282.057 ms 고정.
set -euo pipefail
cd "$(dirname "$0")/../.."
source fmpt/env/cole_1619_env.sh
C0=$1; C1=$2; BV=$3; OUTN=$4; BUILD=${5:-1}
export FMPT_CMAP="$C0:$C0,$C1:$C1" FMPT_CLASSES="$C0,$C1"
RUN=gerrit_cole_fmpt_1619_r2
B=data/features_fmpt/$RUN/$BV
SPLIT=$FMPT_SPLIT
EXCLF=$EXCL
PREP=data/qc/contract_cole_${OUTN#gerrit_cole_fmpt_}
D=data/delivery/$OUTN
P1=${OUTN}_pass1
py() { python3 "$@"; }

if [ "$BUILD" = "1" ]; then
  py fmpt/preprocessing/fmpt_feature_bank.py $CFG --types $C0,$C1 --class-map $C0:$C0,$C1:$C1 --version $BV
  py fmpt/preprocessing/fmpt_fs_rule.py --bank $B/fmpt_c9_scalar.csv --train $DEV --method fixed --fixed-ms 282.057 --lower-ms 60 --max-ankle-height 0.10
fi
# pass 1 → prep (coverage · label conflict) → pass 2
py fmpt/preprocessing/fmpt_delivery_package_v11.py $RUN $BV $SPLIT $P1 $EXCLF
py fmpt/preprocessing/fmpt_contract_extras_v11.py $CFG $B data/delivery/$P1
py fmpt/preprocessing/fmpt_plan_contract_prep.py data/delivery/$P1 $DEV $FEED $PREP
py fmpt/preprocessing/fmpt_delivery_package_v11.py $RUN $BV $SPLIT $OUTN $EXCLF $PREP/extra_exclusions.csv
py fmpt/preprocessing/fmpt_contract_extras_v11.py $CFG $B $D
cp $DEV $D/development_games.csv; cp $EXCLF $D/excluded_prior_test_games.csv
cp $(dirname $SPLIT)/split_summary_provisional.json $D/
cp data/delivery/yu_darvish_fmpt_v8_final/features/fmpt_c9_registry_extras.csv $D/features/   # v7 때 손으로 만든 C9 보조 registry (구종 무관, v1 과 같음)
py fmpt/preprocessing/fmpt_alignment_compare.py $D $DEV
py fmpt/preprocessing/fmpt_plan_contract_v11.py $CFG $B $D $FEED $PREP
py fmpt/preprocessing/fmpt_feature_qc.py $B $DEV $D/features/model_input_allowlist.csv $D/qc
TMPC=$(mktemp -d)
py fmpt/preprocessing/fmpt_context_confound_v11.py $D/pitch_table.csv $FMPT_PICKLEBOT data/runs/$RUN/s3_summary.csv $TMPC
mv $TMPC/pitch_context_M0b.csv $D/features/; mv $TMPC/class_mix_by_factor.csv $TMPC/confound_report.txt $D/qc/; rmdir $TMPC
py fmpt/preprocessing/fmpt_v11_assemble_basic.py $D $FEED
py fmpt/preprocessing/fmpt_v11_season_sets.py $D ${SEAS_A:-2016} ${SEAS_B:-2019}
py fmpt/preprocessing/fmpt_variants_v11.py $CFG $D $D $DEV
py fmpt/preprocessing/fmpt_v11_finalize.py $D
# v1 과 같은 마무리: split 에 없는 경기(unassigned) 투구는 통구간 표본에서도 뺀다 (v1 에서 4투구 수동 처리했던 것)
python3 - "$D" <<'EOF'
import sys, pandas as pd
from pathlib import Path
D = Path(sys.argv[1]); PT = pd.read_csv(D / "pitch_table.csv"); un = PT.split.astype(str).str.startswith("unassigned")
n = {}
for s in ["C9", "A8"]:
    n[s] = int((un & PT[f"include_brwin_{s}"]).sum()); PT.loc[un, f"include_brwin_{s}"] = False
    f = D / f"contract/matrices_{s}_pkh_br/uid_order.csv"; u = pd.read_csv(f)
    u.loc[u.split.astype(str).str.startswith("unassigned"), "include_brwin"] = False; u.to_csv(f, index=False)
PT["include_both_windows"] = PT.include_main.astype(bool) & PT.include_brwin_C9 & PT.include_brwin_A8
PT.to_csv(D / "pitch_table.csv", index=False); print("unassigned brwin → False", n)
EOF
# reader 예시 (v9 ff_vs_sl 과 같은 코드, 설명 문구만 일반화)
sed -e "1s/.*/\"\"\"FMPT 공통 feature 읽는 법 — Cole $C0 vs $C1 묶음 (Darvish v9 와 같은 형식) (실행 지침 T04: \"포맷을 달리하면 reader 와 작은 사용 예시 제공\")./" \
    -e "s/y (FF=0, SL class=1 — 이 묶음에서는 SL slider)/y ($C0=0, $C1=1)/" -e "s/· SL 비율/· $C1 비율/" \
    data/delivery/yu_darvish_fmpt_v9_final/ff_vs_sl/contract/reader_example.py > $D/contract/reader_example.py
echo "DONE $OUTN"
sed -i "s/· FF vs SL 묶음만: include_main_same_season (2019–2023, 메인 권장) · include_main_same_game (민감도)/· include_main_same_season (${SEAS_A:-2016}–${SEAS_B:-2019}, $C1 가 몰린 시즌) · include_main_same_game (민감도)/" $D/contract/reader_variants_example.py
