# Reproducing FMPT RQ1/RQ2

[English](README.md) | [한국어](README_KR.md)

Compute pitch-type trajectories and within-game differences for Darvish and Cueto. Analyses use the same game assignments as modeling and restrict statistical analysis to training games. See the [source result summary, Korean](../../docs/fmpt/rq1_rq2.md).

## Inputs and Environment

Place the team deliveries `fmpt_darvish (sl포함).zip`, `fmpt_darvish(ST-SL).zip`, and `fmpt_cueto.zip` in one directory. `splits/` contains final modeling game assignments. FF–ST assignments were extracted from the Darvish ZIP at game level; the others follow the [modeling source commit](https://github.com/jhkim23/timeseries-team1/commit/cd61b6550c3e1d190b417e2fb09d7d21f6f30656).

Install `numpy`, `scipy`, and `matplotlib` in a Python environment. Run from repository root after setting the archive and working directories. `-X utf8` supports the Korean archive names and help text in Windows terminals.

```powershell
python -m pip install numpy scipy matplotlib
$archives = 'path/to/downloaded-zips'
$work = 'path/to/fmpt-replay'

$jobs = @(
    @{Name='darvish_ff_st'; Archive='fmpt_darvish (sl포함).zip'; Pair='ff_vs_st'},
    @{Name='darvish_ff_sl'; Archive='fmpt_darvish (sl포함).zip'; Pair='ff_vs_sl'},
    @{Name='darvish_st_sl'; Archive='fmpt_darvish(ST-SL).zip'; Pair='st_vs_sl'},
    @{Name='cueto'; Archive='fmpt_cueto.zip'; Pair=$null}
)
foreach ($job in $jobs) {
    $inputDir = Join-Path $work "$($job.Name)/input"
    $outputDir = Join-Path $work "$($job.Name)/output"
    $archive = Join-Path $archives $job.Archive
    $split = Join-Path $inputDir 'split/split_manifest.csv'
    python -X utf8 fmpt/analysis/prepare_final_inputs.py --cohort $job.Name --archive $archive --game-assignment "fmpt/analysis/splits/$($job.Name).csv" --output $inputDir
    if ($LASTEXITCODE -ne 0) { throw "Input preparation failed for $($job.Name)" }
    if ($job.Pair) {
        $analysisOptions = @('--pair', $job.Pair)
    } else {
        $analysisOptions = @('--pitcher', 'cueto')
    }
    python -X utf8 fmpt/analysis/run_darvish.py --input $inputDir --split-file $split --output $outputDir @analysisOptions
    if ($LASTEXITCODE -ne 0) { throw "Analysis failed for $($job.Name)" }
}

$inputDir = Join-Path $work 'darvish_ff_sl/input'
$outputDir = Join-Path $work 'darvish_ff_sl/output'
$split = Join-Path $inputDir 'split/split_manifest.csv'
$archive = Join-Path $archives 'fmpt_darvish (sl포함).zip'
python -X utf8 fmpt/analysis/analyze_darvish_count.py --input $inputDir --split-file $split --output $outputDir
if ($LASTEXITCODE -ne 0) { throw 'Count analysis failed' }
python -X utf8 fmpt/analysis/analyze_darvish_context.py --input $inputDir --split-file $split --output $outputDir --archive $archive
if ($LASTEXITCODE -ne 0) { throw 'Context analysis failed' }
```

## Samples and Outputs

- `prepare_final_inputs.py` applies final game assignments and checks train/validation/test support. For Cueto it refits PKH–BR* interval bounds on final training games and excludes eight FF, five SL, and three SI pitches from the prior main cohort. Darvish comparisons involving SL use 2019–2023.
- `rq1_profiles.csv` contains game-equally weighted training-pitch means and standard deviations for nine C9 features linearly aligned to 32 PKH→FS points.
- `rq2_effects.csv` compares pitch types in games with at least two valid pitches per class. Each pair has 27 phase-feature tests and one actual-duration comparison. Fewer than ten eligible games leads to descriptive mean differences only. `rq2_per_game.csv` records game-level direction; `rq2_sensitivity.csv` and `rq2_no_height.csv` record FS-criterion sensitivity.
- Finding 1's `ff_vs_sl_count_within_game.csv` compares slider proportions at 2–3 versus 0–1 balls within the same game and strike count. `ff_vs_sl_context_specifications.csv` records Holm-adjusted comparisons of six context variables and sample-condition sensitivity.

`results/` stores CSVs needed to inspect the presentation results. Full regenerated tables and figures are written under the chosen working directory's `output/tables/` and `output/figures/`.

## Supporting Experiment: Games Containing All Three Darvish Pitch Types

Compare throwing shoulder and elbow angles in 2019–2023 training games with at least two pitches from each type. This reproduces the supporting experiment's v9 split. The output includes a PNG and a CSV of middle-phase differences and game-bootstrap confidence intervals.

```powershell
$archive = Join-Path $archives 'fmpt_darvish (sl포함).zip'
python -X utf8 fmpt/analysis/plot_matched_pitch_types.py --archive $archive --output (Join-Path $work 'darvish_matched.png')
```
