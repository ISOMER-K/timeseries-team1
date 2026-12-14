# Execution and Reproduction

[English](reproduction.md) | [한국어](reproduction_KR.md)

## 1. Replay Saved Results Without External Inputs

Install `requirements.txt` and run from the repository root:

```powershell
python -m fmpt check
python -m fmpt report --output outputs/fmpt_report
```

This route reads saved evaluation CSVs without fitting models or producing a new evaluation. Report generation does not import the external-data loader, so it works in a fresh clone without the input datasets.

## 2. Re-run RQ1/RQ2

Required team deliveries are `fmpt_darvish (sl포함).zip`, `fmpt_darvish(ST-SL).zip`, and `fmpt_cueto.zip`. Use the exact versions. The [analysis README](../fmpt/analysis/README.md) gives commands for four cohorts.

```powershell
python -X utf8 fmpt/analysis/prepare_final_inputs.py --help
python -X utf8 fmpt/analysis/run_darvish.py --help
```

`prepare_final_inputs.py` applies the final game assignments in [`fmpt/analysis/splits/`](../fmpt/analysis/splits/) and checks train/validation/test counts by comparison. For Cueto it recomputes PKH→BR* ranges on the new training games and checks the 16 excluded pitches. Statistical analyses use training games.

Integration tests check that Cueto and Darvish ST–SL assignments match the saved modeling assignments. The original guides and reports retain the Darvish FF–ST/FF–SL split history.

## 3. Preprocessing and Feature Generation

The preprocessing contributor's unified code is in `fmpt/preprocessing/`. Prepare the original manifests, keypoints, split files, and supporting files under repository-root `data/`. Read the [FMPT guide](../fmpt/README.md) and [original submission guide](fmpt/preprocessing_source/README_ai_en.md).

```powershell
python fmpt/preprocessing/run_pipeline.py --help
python fmpt/preprocessing/fmpt_feature_bank.py --help
```

The original `preprocessing/`, `env/`, and `experiments/` directories are now `fmpt/preprocessing/`, `fmpt/env/`, and `fmpt/experiments/`. Pitcher-specific runners use the relocated paths and require Bash. Add `fmpt/preprocessing` to `PYTHONPATH` when an experiment imports sibling preprocessing modules.

For the final RQ3 comparisons, Cueto and Darvish ST–SL were resplit and preprocessing stages 4→3 and the delivery packages were rebuilt. Those snapshots are preserved in [`fmpt/preprocessing_replay/`](../fmpt/preprocessing_replay/README.md), separately from the unified code because some code and settings differ.

Unified Bash runners copy supporting registries and reader examples from earlier deliveries. A raw-keypoint-only input is therefore insufficient for the complete workflow. Exact supporting files and paths are listed in the original submission guide and scripts.

## 4. RQ3 Inputs and Modeling

Primary scripts are in `fmpt/modeling/darvish_v9/` and `fmpt/modeling/multi/`. They default to repository-root `data/`. To use another location:

```powershell
$env:FMPT_DATA_ROOT = 'D:\research\fmpt-data'
python -m fmpt check --require-data
python -m pip install -r fmpt/modeling/requirements.txt
```

`FMPT_DATA_ROOT` contains the `extracted/` and `work/` layout described in the [data guide](../data/README.md). Keep the original `contract/matrices*`, feature/context files, and StatsAPI feeds. This variable configures the primary modeling loaders; preprocessing and older supporting scripts follow their own configurations and arguments.

The [modeling guide](../fmpt/modeling/README.md) describes execution stages. Registered plans, locks, `STARTED`/`DONE` records, and repeat-test guards are preserved. Running an existing test again in the same report directory is expected to stop. A new experiment needs its own working copy, output location, and frozen plan.

## 5. Extraction and Earlier FML Code

Run video/metadata tools inside `data_extraction/`:

```powershell
Push-Location data_extraction
python -m timeseriesdataset.v2 --help
Pop-Location
```

Video extraction requires a separate inference environment, checkpoints, and source access. See the [extraction README](../data_extraction/README.md). Repository integration did not download video or run pose inference.

The [FML archive](../fml/README.md) preserves the available earlier code. Restoring missing FML implementations and reproducing every historical result were outside the integration scope.
