# 공유용 결과 해설

[RQ3_Visualization_with_explanation.ipynb](RQ3_Visualization_with_explanation.ipynb)는 기존 FML의 Gerrit Cole RQ3 결과를 설명하는 notebook입니다. 저장된 표·그림과 해설을 포함하며, 모델을 새로 학습하지 않습니다. FMPT의 FF–SL 실험 결과와 구분해서 읽습니다.

재실행에는 NumPy, pandas, Matplotlib, IPython과 Jupyter 실행 환경이 필요합니다. Notebook은 현재 위치와 상위 경로의 `analysis/rq3_modeling/`, `rq3_modeling/` 등에서 report 폴더를 찾습니다. 별도 위치의 자료를 사용할 때는 `reports/`의 부모 폴더를 `RQ3_MODEL_DIR`로 지정한 뒤 Jupyter를 시작합니다.

```powershell
$env:RQ3_MODEL_DIR = "C:\path\to\rq3_modeling"
jupyter lab results/RQ3_Visualization_with_explanation.ipynb
```

필요한 report 파일은 다음과 같습니다.

```text
reports/
├─ experiment_registry.csv
├─ prefix_qc_by_split.csv
├─ e3_metrics.csv
├─ e4_metrics.csv
├─ e5_metrics.csv
├─ e3_training_loss.csv
├─ e6_candidate_rankings.csv
├─ e6_e7_frozen_candidates.csv
├─ e6_seed_stability_metrics.csv
└─ e7_recovery/
   ├─ e7_metrics.csv
   ├─ e7_paired_comparisons.csv
   └─ e7_confusion_matrices.csv
```

2026-12-12 정리 시 이 checkout에서는 해당 report CSV를 찾지 못했습니다. 저장된 출력은 보존했으며, 전체 재실행과 결과 수치의 원본 대조는 수행하지 않았습니다.
