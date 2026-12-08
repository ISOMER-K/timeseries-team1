# Name-selected GPU sequence recovery — 2026-11-05

The cached Picklebot source has observed `pitcher` names with `(R)` suffixes
and FF/SI codes, but no MLBAM pitcher ID columns. The prior ID-selected Ohtani
metadata run correctly matched zero rows and stopped before model inference.
Its empty output, logs and exit marker are preserved.

The corrected launcher uses `--pitcher-names` together with `--hands R` and
`--pitch-types FF,SI` for metadata selection and actual catalog extraction
selection. The existing metadata implementation obtains the hand from the
observed source suffix before filtering. No MLBAM ID is invented: the new
catalog gate requires `pitcher_mlbam_id` to remain null.

Prepared roots use `*_ff_si_20261105_names_v1_gpu`. Each must pass the actual
cached metadata command, official schema validation, extraction dry-run, and
in-memory catalog target gate before any GPU job starts. Preflight child
processes block model/video imports and socket connections. Expected counts:

| Name | Total | FF | SI |
|---|---:|---:|---:|
| Shohei Ohtani | 1558 | 1418 | 140 |
| Yu Darvish | 3599 | 2443 | 1156 |
| Jacob deGrom | 4004 | 3381 | 623 |
| Zack Greinke | 5496 | 4670 | 826 |

The launcher rechecks each prepared catalog and then runs the explicit CUDA
extraction command with the same name/hand/type filters. The guard requires
CUDA and an RTX 5070 Ti. The sequence initially retained MP4s for deferred QC;
that policy was corrected after review. Cole is not rerun. New logs, timing and
exit markers use the `names_20261105` suffix; older evidence is preserved.

Local checks: `bash -n`, compileall, 188 tests passed and one synthetic PyAV
test skipped because `av` is absent locally. The four new offline gate fixtures
cover accepted observed names/hand/null IDs and rejection of wrong hand,
missing source hand suffix, or an invented ID. This snapshot has no `.git`;
`git diff --check` reports that limitation and new-file `--no-index --check`
checks reported no whitespace errors.

All four real cached preflights passed, with exact counts, unique URLs and null
MLBAM IDs. Each extraction dry-run used the same observed name/R/FF-SI filters
against actual catalog targets and selected exactly the expected asset count
with zero missing/invalid/orphan skips. Evidence is in `preflight_all_passed.json`
and the exact Ohtani invocation/environment is in `shohei_ohtani_dry_run.json`.

The sequence launched at 2026-11-05 01:21:21 KST in tmux
`pitchers_gpu_names_20261105`. Launcher PID 2053924, extraction CLI PID 2053983
and CUDA extractor PID 2054017 were observed. The guard reported RTX 5070 Ti /
CUDA 12.8 / cuda:0. The actual saved run configuration confirms FP16 forwards,
`on_demand_v1`, retained video cache, empty pitcher-ID filters and the requested
name/R/FF-SI selection. The remote deployment/start record is
`$RUN/recovery_names_20261105/name_queue_start.json`; the new log is
`$RUN/pitcher_sequence_gpu_names_20261105.log`. Older exit-0/exit-2 records,
empty Ohtani output and Cole outputs were preserved.

## Video-cache cleanup — 2026-11-05

Structural validation reads the raw NPZ arrays, manifest and saved source hash;
it does not need cached MP4 files. The extractor now defaults to deleting each
MP4 and its cache sidecar after that clip is processed. Deferred visual QC still
expects a local cached MP4, so a later visual review must explicitly reacquire
the requested source video; it must not retain every clip in advance.

At 11:35 KST, 7,697 completed MP4 cache files (41,503,633,225 bytes) were
deleted across completed output datasets, including Cole and Ohtani. Raw NPZ,
manifests, source snapshots, QC images and provenance were preserved. Darvish
was still extracting, so its 1,240 then-present MP4s were left in place and a
tmux cleanup watcher was started to delete them after its extractor exits. The
updated extractor is staged for the remaining pitcher runs; their old launcher
environment variable is ignored by the new cache-retention setting.
The local workspace's separate 2D pilot cache also had 20 MP4 files (113,074,429
bytes); those were removed as well. A later inventory found only Darvish's
active cache under the remote output root.
