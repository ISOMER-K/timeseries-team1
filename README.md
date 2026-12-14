# FMPT · Pitch-Type Analysis from Broadcast 2D Pose

[English](README.md) | [한국어](README_KR.md)

A team research project investigating whether **pre-release pitching motion can distinguish pitch types thrown by the same pitcher**. The study uses 2D pose from broadcast video between peak knee height (PKH) and foot strike (FS), and evaluates models on held-out games.

The repository centers on **FMPT (From Motion to Pitch Type)**. The earlier FML (From Motion to Location) study is preserved in [`fml/`](fml/README.md).

**[ISOMER-K](https://github.com/ISOMER-K) (`kdh`) proposed the research topic and central idea and led the end-to-end study design.** Team members implemented the extraction, preprocessing and feature engineering, statistical analysis, and modeling components. See [Contributions and Research Design](CONTRIBUTORS.md).

![Saved FMPT test results](assets/fmpt_overview.png)

## Quick Start: Explore the Saved Results

Use Python 3.11 or later. These commands rebuild the overview from saved evaluation CSVs without external video or pose inputs.

```powershell
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m fmpt check
python -m fmpt report --output outputs/fmpt_report
```

On macOS or Linux, activate the environment with `source .venv/bin/activate`. The report writes `fmpt_summary.csv` and `fmpt_overview.png`. Original evaluation CSVs, registered plans, and model-selection records are in [`fmpt/modeling/reports/`](fmpt/modeling/reports/).

`check` validates saved reports and registered-plan hashes and separately reports external-input availability. Use `python -m fmpt check --require-data` to require the modeling inputs as well.

## Research Workflow

1. Extract COCO-17 2D pose and connect each video to its pitch, game, and original pitch-type label.
2. Handle low-confidence coordinates and missing observations, detect PKH and FS, and normalize by each pitch's torso length.
3. Linearly align PKH→FS motion to 32 points and retain actual elapsed time as a separate input.
4. RQ1 describes pitch-type trajectories and variability; RQ2 compares pitch types within training games.
5. RQ3 compares pre-pitch context, key poses, intermediate trajectories, and elapsed time through staged inputs.

Preprocessing and RQ1/RQ2 use **C9: eight joint angles plus wrist-to-pelvis distance**. The saved primary RQ3 ladders default to **A8**, which excludes the distance feature. C9 and other representations also appear in supporting experiments. Consult each configuration and report for its exact setting.

## Saved Main Results

ROC-AUC on game-level test splits. P4 uses the motion trajectory and actual duration; brackets show the original reports' game-bootstrap 95% confidence intervals.

| Comparison | Test pitches | B1 context | P2 two poses | P4 trajectory + timing [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Darvish FF vs ST | 232 | 0.55 | 0.78 | 0.90 [0.85, 0.95] |
| Darvish FF vs SL | 120 | 0.67 | 0.72 | 0.77 [0.64, 0.89] |
| Darvish ST vs SL | 105 | 0.58 | 0.67 | 0.76 [0.68, 0.83] |
| Cueto FF vs SL | 62 | 0.53 | 0.60 | 0.82 [0.74, 0.90] |
| Cueto FF vs SI | 48 | 0.74 | 0.58 | 0.61 [0.47, 0.77] |
| Cueto SL vs SI | 50 | 0.59 | 0.64 | 0.78 [0.67, 0.91] |

Performance varies across pitch pairs, and pose inputs do not outperform context in every comparison. See the [results guide](docs/results.md), [RQ1/RQ2 source report, Korean](docs/fmpt/rq1_rq2.md), and [full RQ3 source report, Korean](fmpt/modeling/reports/multi_v3/README.md).

The study is a **retrospective PKH→FS analysis** using events detected from full clips. Its scope is limited by class support, small test-game samples, 2D observations, event detection, and season, camera, and game-context effects. The results do not establish online pitch anticipation or 3D biomechanical measurements.

## Repository Layout

| Path | Contents |
| --- | --- |
| [`data_extraction/`](data_extraction/README.md) | Shared video/pose extraction and metadata linkage |
| [`fmpt/preprocessing/`](fmpt/README.md) | Unified v11 preprocessing and feature generation |
| [`fmpt/preprocessing_replay/`](fmpt/preprocessing_replay/README.md) | Cueto v3 and Darvish ST–SL snapshots used after the final resplits |
| [`fmpt/analysis/`](fmpt/analysis/README.md) | Final RQ1/RQ2 and context analyses, assignments, and results |
| [`fmpt/modeling/`](fmpt/modeling/README.md) | RQ3 models, pitch-pair comparisons, diagnostics, plotting scripts, and saved reports |
| [`fml/`](fml/README.md) | Earlier location-analysis and prediction code and records |
| [`docs/`](docs/README.md) | Current guides, research reports, and historical design records |
| [`data/README.md`](data/README.md) | External input versions and directory layout |

## Reproduction and Validation

Full analysis and training require the external input datasets supplied by the team. Versions, final splits, and execution order are described in the [reproduction guide](docs/reproduction.md). Raw video, pose arrays, model checkpoints, and local backups are managed separately.

```powershell
python -m pip install -r requirements-dev.txt
python -m pytest -q
```

Integration validation covered saved-report replay, registered-plan hashes, agreement between final analysis and modeling assignments, CLIs, and synthetic-input behavior. Full retraining and a new test evaluation were not performed with the final external inputs. See the [integration record](docs/integration/README.md) for the exact scope.

## Contributions and Provenance

[CONTRIBUTORS.md](CONTRIBUTORS.md) describes research conception, end-to-end design, and team implementation contributions. The [source manifest](docs/integration/source_files.csv) identifies original branches, commits, and hashes.
