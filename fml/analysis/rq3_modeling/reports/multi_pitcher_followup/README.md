# Ohtani / Yu Darvish RQ3 follow-up

## Status and interpretation

- **Status:** all 7 preselected conditions were fit on each pitcher's Train+Validation rows and evaluated once on the locked, game-disjoint Test split. This produced 28 model × target × pitcher score rows.
- **Interpretation:** exploratory transfer analysis. A pooled zone-count source-coverage check happened before this follow-up's split lock. The later Test scores did not guide changes to models, inputs, or hyperparameters.
- **Test access:** prediction IDs and probabilities were saved to `test_predictions_target_free.csv` with `truth_loaded=False`; only then were the Test Statcast zones read by exact source-row pointer and identity crosscheck. No Test predictions were regenerated after target access.
- **No existing Cole/RQ1/RQ2 results were edited.** The input archives were worked on through isolated copies.

## Main results

Metrics below are rounded to 3 decimals for display; `test_metrics.csv` holds the full stored precision. The interval is the 95% game-cluster bootstrap interval for Macro F1 (2,000 resamples). The 13-zone Macro F1 uses the fixed 13-class target order, with unobserved classes scored as zero by the project's existing metric function; Balanced Accuracy averages classes observed in the Test sample.

Zone class IDs 0–12 correspond, in order, to raw Statcast zones `(1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14)`.

| 선수 | 모델 | 입력 표현 | 예측 목표 | 입력 변수 수 | Test 투구 수 | Accuracy | Macro F1 | Balanced Accuracy | Log Loss | Macro F1 95% 경기 Bootstrap 구간 |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|
| Ohtani | 학습 표본 클래스 비율 기준선 | 입력 없음 (Train+Validation의 정답 비율) | 13개 위치 구역 | 0 | 167 | 0.281 | 0.034 | 0.077 | 2.137 | [0.025, 0.041] |
| Ohtani | 학습 표본 클래스 비율 기준선 | 입력 없음 (Train+Validation의 정답 비율) | 스트라이크존 안/밖 | 0 | 167 | 0.677 | 0.404 | 0.500 | 0.630 | [0.378, 0.423] |
| Ohtani | 투구 전 경기 상황 로지스틱 회귀 | 투구 전 경기 상황 22개 | 13개 위치 구역 | 22 | 167 | 0.317 | 0.074 | 0.095 | 2.198 | [0.051, 0.090] |
| Ohtani | 투구 전 경기 상황 로지스틱 회귀 | 투구 전 경기 상황 22개 | 스트라이크존 안/밖 | 22 | 167 | 0.677 | 0.404 | 0.500 | 0.610 | [0.378, 0.423] |
| Ohtani | 경기 상황·포즈 요약 나이브 베이즈 | 경기 상황·포즈·관절 기하 요약 226개 | 13개 위치 구역 | 226 | 167 | 0.012 | 0.008 | 0.054 | 25.014 | [0.000, 0.021] |
| Ohtani | 경기 상황·포즈 요약 나이브 베이즈 | 경기 상황·포즈·관절 기하 요약 226개 | 스트라이크존 안/밖 | 226 | 167 | 0.605 | 0.491 | 0.500 | 2.224 | [0.406, 0.566] |
| Ohtani | DTW 정렬 기하 시계열 TCN | 32프레임 × 17채널 | 13개 위치 구역 | 17 | 167 | 0.090 | 0.059 | 0.095 | 2.529 | [0.035, 0.073] |
| Ohtani | DTW 정렬 기하 시계열 TCN | 32프레임 × 17채널 | 스트라이크존 안/밖 | 17 | 167 | 0.515 | 0.485 | 0.492 | 0.698 | [0.382, 0.565] |
| Ohtani | DTW 정렬 기하·시간 시계열 TCN | 32프레임 × 19채널 | 13개 위치 구역 | 19 | 167 | 0.060 | 0.034 | 0.076 | 2.568 | [0.015, 0.049] |
| Ohtani | DTW 정렬 기하·시간 시계열 TCN | 32프레임 × 19채널 | 스트라이크존 안/밖 | 19 | 167 | 0.527 | 0.488 | 0.491 | 0.694 | [0.400, 0.556] |
| Ohtani | 원래 시간축 기하 시계열 TCN | 32프레임 × 80채널 | 13개 위치 구역 | 80 | 167 | 0.174 | 0.059 | 0.079 | 2.461 | [0.025, 0.106] |
| Ohtani | 원래 시간축 기하 시계열 TCN | 32프레임 × 80채널 | 스트라이크존 안/밖 | 80 | 167 | 0.479 | 0.478 | 0.533 | 0.718 | [0.388, 0.551] |
| Ohtani | 관절 좌표 시계열 GRU | 32프레임 × 87채널 | 13개 위치 구역 | 87 | 167 | 0.078 | 0.048 | 0.059 | 2.553 | [0.024, 0.066] |
| Ohtani | 관절 좌표 시계열 GRU | 32프레임 × 87채널 | 스트라이크존 안/밖 | 87 | 167 | 0.581 | 0.538 | 0.540 | 0.688 | [0.447, 0.616] |
| Darvish | 학습 표본 클래스 비율 기준선 | 입력 없음 (Train+Validation의 정답 비율) | 13개 위치 구역 | 0 | 181 | 0.331 | 0.038 | 0.077 | 2.209 | [0.034, 0.042] |
| Darvish | 학습 표본 클래스 비율 기준선 | 입력 없음 (Train+Validation의 정답 비율) | 스트라이크존 안/밖 | 0 | 181 | 0.657 | 0.397 | 0.500 | 0.643 | [0.375, 0.417] |
| Darvish | 투구 전 경기 상황 로지스틱 회귀 | 투구 전 경기 상황 22개 | 13개 위치 구역 | 22 | 181 | 0.320 | 0.057 | 0.088 | 2.213 | [0.044, 0.072] |
| Darvish | 투구 전 경기 상황 로지스틱 회귀 | 투구 전 경기 상황 22개 | 스트라이크존 안/밖 | 22 | 181 | 0.669 | 0.444 | 0.520 | 0.615 | [0.399, 0.489] |
| Darvish | 경기 상황·포즈 요약 나이브 베이즈 | 경기 상황·포즈·관절 기하 요약 226개 | 13개 위치 구역 | 226 | 181 | 0.055 | 0.041 | 0.087 | 16.427 | [0.018, 0.061] |
| Darvish | 경기 상황·포즈 요약 나이브 베이즈 | 경기 상황·포즈·관절 기하 요약 226개 | 스트라이크존 안/밖 | 226 | 181 | 0.558 | 0.460 | 0.471 | 1.903 | [0.412, 0.504] |
| Darvish | DTW 정렬 기하 시계열 TCN | 32프레임 × 17채널 | 13개 위치 구역 | 17 | 181 | 0.050 | 0.026 | 0.045 | 2.532 | [0.007, 0.043] |
| Darvish | DTW 정렬 기하 시계열 TCN | 32프레임 × 17채널 | 스트라이크존 안/밖 | 17 | 181 | 0.580 | 0.487 | 0.495 | 0.673 | [0.406, 0.551] |
| Darvish | DTW 정렬 기하·시간 시계열 TCN | 32프레임 × 19채널 | 13개 위치 구역 | 19 | 181 | 0.066 | 0.036 | 0.061 | 2.524 | [0.021, 0.049] |
| Darvish | DTW 정렬 기하·시간 시계열 TCN | 32프레임 × 19채널 | 스트라이크존 안/밖 | 19 | 181 | 0.602 | 0.535 | 0.535 | 0.681 | [0.467, 0.598] |
| Darvish | 원래 시간축 기하 시계열 TCN | 32프레임 × 80채널 | 13개 위치 구역 | 80 | 181 | 0.072 | 0.038 | 0.090 | 2.562 | [0.012, 0.071] |
| Darvish | 원래 시간축 기하 시계열 TCN | 32프레임 × 80채널 | 스트라이크존 안/밖 | 80 | 181 | 0.641 | 0.391 | 0.487 | 0.659 | [0.369, 0.411] |
| Darvish | 관절 좌표 시계열 GRU | 32프레임 × 87채널 | 13개 위치 구역 | 87 | 181 | 0.105 | 0.087 | 0.118 | 2.531 | [0.048, 0.123] |
| Darvish | 관절 좌표 시계열 GRU | 32프레임 × 87채널 | 스트라이크존 안/밖 | 87 | 181 | 0.586 | 0.508 | 0.511 | 0.674 | [0.427, 0.578] |

**What these numbers show.** The 13-zone results are weak for every condition: observed Macro F1 spans 0.008–0.074 for Ohtani and 0.026–0.087 for Darvish. The largest descriptive 13-zone values are 투구 전 경기 상황 로지스틱 회귀 for Ohtani (0.074) and 관절 좌표 시계열 GRU for Darvish (0.087). For Inside/Outside, the largest descriptive Macro F1 is 관절 좌표 시계열 GRU for Ohtani (0.538; interval 0.447–0.616) and DTW 정렬 기하·시간 시계열 TCN for Darvish (0.535; 0.467–0.598). These are summaries of the frozen Test run, not a post-Test model selection.

Accuracy can look much higher than Macro F1 because the class balance favors the majority class: for example, Ohtani's 학습 표본 클래스 비율 기준선 Inside/Outside Accuracy is 0.677 while Macro F1 is 0.404. The 13-zone matrix also shows 학습 표본 클래스 비율 기준선 predicting the most common class for every pitch. 경기 상황·포즈 요약 나이브 베이즈 produced very high 13-zone Log Loss (25.014 Ohtani, 16.427 Darvish), indicating very poor probability quality in this run; those values are retained as observed.

Game intervals are wide for several sequence conditions, and each Test split contains only 12 Ohtani games and 15 Darvish games. Rare zone classes have very small support. The results do not establish generalization to future seasons, other pitchers, or a live prediction setting.

## Inputs and model conditions

The 7-condition shortlist was fixed from the existing Cole RQ3 candidate families before calculating Ohtani/Darvish Test metrics. Every condition ran on both tasks: 13-zone class prediction (13개 위치 구역) and binary inside/outside (스트라이크존 안/밖, inside = raw Statcast zones 1–9; outside = 11–14).

| Model | Per-pitch input | Fit / output |
|---|---|---|
| 학습 표본 클래스 비율 기준선 | No pitch features | Train+Validation class-frequency probability baseline. |
| 투구 전 경기 상황 로지스틱 회귀 | 22 pre-pitch context columns: count, outs, inning, score, binary base occupancy, batter stance, pitcher throws, and top/bottom | Train+Validation-fitted multinomial logistic model. |
| 경기 상황·포즈 요약 나이브 베이즈 | 226-vector: context plus existing E2 pose summaries and joint geometry-change summaries | Train+Validation-only imputation and Gaussian Naive Bayes. |
| DTW 정렬 기하 시계열 TCN | 32 × 17 DTW-aligned geometry tensor | Train+Validation-only DTW template/scaler and small TCN. |
| DTW 정렬 기하·시간 시계열 TCN | 32 × 19: aligned geometry plus elapsed time and source duration | Same Train+Validation-only DTW template/scaler and small TCN. |
| 원래 시간축 기하 시계열 TCN | 32 × 80: original-order geometry, timing, confidence, and validity masks | Original 30 fps order; small TCN. |
| 관절 좌표 시계열 GRU | 32 × 87: 12 joint coordinates, timing, confidence, and validity masks | Original 30 fps order; small GRU. |

Variable-length PKH-to-FS prefixes contain 5–32 frames; temporal sequences are padded to 32 without truncation. The full-clip automatic PKH/FS detector is retrospective and has no manual event adjudication, so these outputs are not evidence of a real-time detector or forecast.

All learned imputers, encoders/scalers, class weights, DTW templates, and model weights used only the locked Train+Validation partition for final refit. Neural conditions used 20 fixed epochs and seed 42; no early stopping or Test-based tuning was used. All models for a pitcher share the same Test `pitch_uid` list.

## Cohort, identity, and split audit

Official Baseball Savant Statcast CSVs were used for pitch targets, with MLB StatsAPI play identity and exact pitch/game/date/type/pitcher crosschecks. The official Statcast CSV field documentation describes the source fields used for pitch, game, and zone data: [Baseball Savant CSV documentation](https://baseballsavant.mlb.com/csv-docs).

| Player | Train pitches / games | Validation pitches / games | Test pitches / games | Eligible total |
|---|---:|---:|---:|---:|
| Ohtani | 973 / 66 | 85 / 7 | 167 / 12 | 1,225 |
| Yu Darvish | 1,049 / 97 | 275 / 22 | 181 / 15 | 1,505 |

Groups were split by `game_pk` using SHA-256 of `rq3_external_group_split_v1:<game_pk>`: buckets <70 Train, <85 Validation, otherwise Test. The runner checked that no `game_pk` or `pitch_uid` crossed partitions.

The raw candidate counts were 1,558 Ohtani and 3,599 Darvish. The eligibility rules required an exact source identity, an existing preprocessing keep decision, a valid ordered PKH→FS event, a 5–32 frame prefix, and source FPS >45 fps before `decimate_2`. Darvish consequently lost 1,230 native/low-FPS candidates under that predeclared comparison rule. There were 3 Ohtani and 2 Darvish candidates without an observed external target join, plus additional selection/event/prefix/type exclusions recorded in `input_audit.csv`.

DTW originally stopped because one Darvish Train pitch had a frame with zero finite geometry channels. Before any Test zone was read, that pitch was removed from the **shared cohort for all models** and recorded in `input_quality_exclusions.csv`; Ohtani had no such pitch. This left Darvish Train at 1,049. The exclusion is input-quality based, not label based.

Official source export provenance (the downloads themselves were kept in a temporary working directory, not added to the repository):

| Player | MLBAM ID | Seasons requested | Source CSV rows | SHA-256 |
|---|---:|---|---:|---|
| Ohtani | 660271 | 2018, 2020–2023 | 2,998 | `26a314f033e513ccdbbcb6777a1a91e4f2e48292a415e6c96c7990ec4ed8458f` |
| Yu Darvish | 506433 | 2016–2023 | 7,124 | `7d5c7d6aaf373c742bed3f94d7ccc3efb8f1357cb8aeb96e63bf40e0a43a2fbb` |

## Figures and detailed artifacts

Figures are generated from stored result CSVs only; `plot_results.py` does not open raw labels or refit models. It can regenerate all six PNGs in `figures/`.

- `figures/test_macro_f1_game_bootstrap.png` — point estimates and game-cluster intervals. The point and interval show descriptive uncertainty, not an additional Test-based selection rule.
- `figures/test_accuracy_vs_macro_f1.png` — paired Accuracy and Macro F1; the gap reflects the effect of imbalanced class support.
- `figures/ohtani_zone_confusions.png`, `figures/darvish_zone_confusions.png` — row-normalized 13-zone confusion matrices; class support is printed beside each true class.
- `figures/inside_outside_confusions.png` — binary confusion counts for every condition and pitcher.
- `figures/training_loss_curves.png` — Train loss over the fixed 20 epochs. These are not validation or Test learning curves.

Detailed tables:

- `test_metrics.csv`: all 28 model × target × pitcher rows, including Accuracy, Macro F1, Balanced Accuracy, Log Loss, and bootstrap intervals for all four metrics.
- `per_class_metrics.csv`: precision/recall/F1/support for every fixed class.
- `confusion_matrices.csv`: exact confusion counts (class order 0–12 for zone; 0 inside / 1 outside for binary).
- `game_bootstrap_ci.csv`: 95% game-cluster intervals for Accuracy, Macro F1, Balanced Accuracy, and Log Loss.
- `paired_comparisons.csv`: paired, same-pitch, same-game bootstrap comparisons for the predeclared frequency baseline/context model, DTW geometry/geometry-plus-time models, and original-time TCN/GRU pairs.
- `test_predictions_target_free.csv`: saved predictions and class probabilities with no truth column.
- `test_access_audit.csv`: target-access order and target counts.
- `selection_lock.json`: fixed model list, group assignments, candidate IDs, rules, and input hashes.
- `input_audit.csv`, `input_quality_exclusions.csv`: inclusion and exclusion accounting.
- `feature_lineage.csv`, `fit_log.csv`, `training_loss.csv`: input widths, fit duration/status, and train loss by epoch.
- `run_manifest.json`: run status, report hashes, target-access statement, and exploratory-only reason.

## Re-run notes and limits

Model scoring can be replayed with:

```bash
PYTHONPATH=analysis/rq3_modeling/src:<cv-site-packages>:<timeseries-site-packages> \
  python analysis/rq3_modeling/scripts/run_multi_pitcher_followup.py \
  --sources-json <isolated-input-manifest.json> \
  --output analysis/rq3_modeling/reports/multi_pitcher_followup
```

The original enriched input copies, downloaded Statcast CSVs, and environment-specific source manifest used for this run were under `/private/tmp`; only their hashes and public-source request metadata are retained here. They must be recreated before replay on another machine. The follow-up runner is separate from the Cole final Test recovery and does not change the original RQ3 selection lock or evaluation records.
