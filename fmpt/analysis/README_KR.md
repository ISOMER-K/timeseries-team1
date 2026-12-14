# FMPT RQ1·RQ2 재현

[English](README.md) | [한국어](README_KR.md)

다르빗슈와 쿠에토의 구종별 자세 궤적과 같은 경기 안의 구종 차이를 계산한다. 모델링과 동일한 경기 분할을 사용하며, 통계 분석에는 학습 경기만 사용한다. [결과 요약과 표](../../docs/fmpt/rq1_rq2.md)

## 입력과 환경

공용 Google Drive에 전달된 `fmpt_darvish (sl포함).zip`, `fmpt_darvish(ST-SL).zip`, `fmpt_cueto.zip`을 한 폴더에 내려받는다. `splits/`는 최종 모델링 분할에 대응하는 경기 배정표다. FF–ST 배정표는 다르빗슈 ZIP의 기존 분할을 경기 단위로 정리한 값이다. 나머지 배정표는 [모델링 기준 커밋](https://github.com/jhkim23/timeseries-team1/commit/cd61b6550c3e1d190b417e2fb09d7d21f6f30656)에 맞췄다.

Python 3의 가상환경에 `numpy`, `scipy`, `matplotlib`를 설치한다. 저장소 루트에서 경로 두 곳을 지정해 실행한다. `-X utf8`은 Windows 터미널에서도 한글 경로와 도움말을 같은 인코딩으로 처리한다.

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

## 표본과 결과 파일

- `prepare_final_inputs.py`는 ZIP을 읽어 최종 경기 분할을 적용하고, 조합별 학습·검증·테스트 투구 수를 확인한다. 쿠에토는 최종 학습 경기에서 PKH–BR* 허용 범위를 다시 맞추고 기존 주 표본 중 포심 8구, 슬라이더 5구, 싱커 3구를 제외한다. 다르빗슈의 슬라이더 포함 조합에는 2019–2023년 자료를 쓴다.
- RQ1의 `rq1_profiles.csv`에는 최고 무릎 높이(PKH)에서 앞발 착지(FS)까지 C9 아홉 특징을 32점으로 선형 정렬한 학습 투구의 경기 균등 가중 평균과 표준편차가 있다.
- RQ2의 `rq2_effects.csv`에는 구종별 유효 투구가 각각 2구 이상인 경기에서 비교한 효과가 있다. 각 조합에서 초·중·후반 특징 27개와 실제 구간 소요 시간 1개를 평가한다. 적격 경기가 10개 미만이면 평균 차이만 제시한다. `rq2_per_game.csv`에는 경기별 방향, `rq2_sensitivity.csv`와 `rq2_no_height.csv`에는 착지 기준에 따른 민감도 결과가 있다.
- Finding 1의 `ff_vs_sl_count_within_game.csv`는 같은 경기·스트라이크 수에서 2–3볼과 0–1볼의 슬라이더 비율을 비교한다. `ff_vs_sl_context_specifications.csv`에는 여섯 상황 변수의 Holm 보정 결과와 표본 조건을 달리한 비교를 담았다.

`results/`에는 발표 결과를 확인하는 데 필요한 CSV를 저장했다. 각 명령으로 생성된 전체 표와 분석 그림은 지정한 작업 폴더의 `output/tables/` 및 `output/figures/`에서 확인할 수 있다.

## 보조 실험 · 다르빗슈 세 구종이 모두 있는 경기

세 구종이 각각 2구 이상 있는 2019–2023년 학습 경기에서 투구 어깨·팔꿈치 각도를 비교한다. 여기서는 보조 실험 당시의 v9 분할을 재현한다. PNG 옆에 중반 각도 차이와 경기 부트스트랩 신뢰구간을 담은 CSV가 생성된다.

```powershell
$archive = Join-Path $archives 'fmpt_darvish (sl포함).zip'
python -X utf8 fmpt/analysis/plot_matched_pitch_types.py --archive $archive --output (Join-Path $work 'darvish_matched.png')
```
