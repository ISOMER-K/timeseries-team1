#!/usr/bin/env bash
# 전처리 + feature engineering 전체를 처음부터 한 번에 실행 (30fps 통일, v2)
#   단계 1 영상 선별 → 2 프레임 정제 → 4 이벤트 → 3 정규화 → 5 기준 정렬 → 6 품질 → 7 DBA 정렬 → 8 feature
#   → RQ3 입력 → 계보 왕복 검증 → 정렬 방법 비교 → 공유용 압축본
# 사용법: bash preprocessing/run_all.sh [config.yaml]   (기본 config_gerrit_cole.yaml. 어느 폴더에서 실행해도 됨)
# 결과: data/runs/<dataset.name>/  (중간 결과 포함 전부 남음. 다시 실행하면 같은 폴더를 덮어씀)
# 필요 패키지: numpy, pandas, scipy, matplotlib, pyyaml
set -euo pipefail
CFG=${1:-config_gerrit_cole.yaml}
cd "$(dirname "$0")"                    # 코드 폴더(preprocessing/)에서 실행. 데이터는 ../data/
if [ ! -f ../data/raw/manifest_ids.csv ]; then
  echo "[입력 준비] manifest_ids.csv 가 없어 prepare_inputs.py 실행"; python prepare_inputs.py
fi
python run_pipeline.py "$CFG"          # 단계 1 → 2 → 4 → 3 → 5 → 6 → 7 → 8
python rq3_inputs.py "$CFG"            # RQ3 입력 (cutoff 이전 frame 만, all_data template)
python verify_lineage.py "$CFG"        # 원본 → 정제 → 정규화 → 정렬 → feature 왕복 검증
python compare_alignment.py "$CFG"     # DBA / 이벤트 구간 선형 / 전체 선형 비교
python export_compact.py "$CFG"        # 공유용 pose_compact.npz
echo "완료"
