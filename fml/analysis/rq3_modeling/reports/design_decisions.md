# RQ3 design decisions and source review

## Source review order

1. The original `docs/project_design.md`, `docs/project_design_detailed.md`, and `docs/team_execution_checklist.md` are absent from the checked-out `cm` tree and the received team ZIP. The user-provided Downloads README and `CODEX_PROMPT_RQ3_cm.md` instructions were read before implementation.
2. The received team ZIP contains the RQ2 location handoff files `HANDOFF.md`, `HANDOFF_AI.md`, and `README.md`. The AI handoff says PKH→detected FS is the tested primary window; event annotations are found from the full clip, making the pilot retrospective; full-motion arrays and paths are not ready-made model inputs.
3. Candidate `TimeSeriesProject_v2` docs D05, D06 and D07 were reviewed. D05 records that the selected keypoints are v1; D06 documents full-clip features and all-data DTW scope; D07 documents centered smoothing. The candidate `s2_clean.py` copies `xy_raw` directly from resampling, while its downstream full-clip masks and normalization are not reused.
4. The v2 source `docs/results_README.md` explicitly records `affine_method = none` and `A = A_uncal`:

- `15`: `| 카메라 보정 | 검증 후 "보정 없음" | 같음. `affine_method = none`, `A` = `A_uncal` 로 명시. v2 데이터 재검증·전후 비교도 같은 결론 (D01, `docs/affine_before_after_comparison.md`) |`
- `62`: `| `affine_method`, `coord_stream` | | `none`, `A_uncal` |`

5. The user-confirmed `Gerrit_Cole_FF_split_v1` decision is dated 2026-11-08. Split counts, game lists, pitch/video/game disjointness, the dedicated ZIP Train byte match, and approved source hashes were checked. Approved inputs match the candidate exactly:

- `features_scalar.csv`: `d0488b704f3eeeefb6bc1c35fc03d786fc41f6ecacd49580d8a79a5c5ec8513e`
- `labels_context.csv`: `245e800b18631cd3437a1f59f38279a4e498595a2870d6734594291e97328df7`
- `s1_selection.csv`: `3640b9783c0970d3d1eb8cf23490231eaddf8582e206adbdd34e436de91b0fd5`

6. Source-code evidence for the v1 raw mapping, resampling, full-clip processing and the fields excluded from the new prefix path:

- `docs/decisions/D05_keypoint_version_and_ids.md` line 34: `**keypoint 는 v1 을 그대로 쓴다** (사용자 결정). 지금까지의 전처리·feature 결과와 검증이 v1 기준이고, 좌표 자체는 사실상 같다.`
- `docs/decisions/D05_keypoint_version_and_ids.md` line 47: `- raw keypoint 파일 5,977개의 sha256 을 `manifest_ids.csv` 의 `raw_sha256` 에 기록 (`keypoint_file` 없는 154개 제외).`
- `preprocessing/s2_clean.py` line 53: `return kp[0::k], sc[0::k], t[0::k], fi[0::k], box[0::k], cutk[0::k], f"decimate_{k}"`
- `preprocessing/s2_clean.py` line 142: `kp_raw = kp.copy()`
- `preprocessing/s2_clean.py` line 178: `xy=X.astype(np.float32), xy_raw=kp_raw.astype(np.float32),`
- `preprocessing/s3_normalize.py` line 58: `gL = R.groupby(gk).L_stance.transform("median")`
- `preprocessing/s3_normalize.py` line 60: `R["L_source"] = np.where(R.L_stance.notna(), "stance", np.where(gL.notna(), "game_median", "pkh_self"))`
- `preprocessing/s4_events.py` line 68: `br = w.start + int(np.nanargmax(wr_v[w]))`
- `preprocessing/s4_events.py` line 72: `fs = None; fs_method = None`
- `preprocessing/s4_events.py` line 105: `xy = c["xy"].astype(float); t = c["timestamps_sec"]; L = float(c["torso_px"])`
- `preprocessing/s8_features.py` line 295: `A_ns = (c["xy_unsmoothed"].astype(np.float64) - r["origin_px"]) / r["L_px"]`
- `docs/decisions/D07_timing_resolution_and_smoothing.md` line 63: `- SG 평활은 중심 창(팔 5 frame)이라 cutoff 직전 ≈2 frame 의 값에 cutoff 이후 frame 이 섞인다 (RQ3 주의, D06).`

## E0 ruling

E0 passed its split, schema, identity-join, event-map, target-mapping and prefix-invariance gates. The approved split has Train 43 games/1040 pitches, Validation 10/249, and Test 13/333; no game, pitch or video ID overlaps across splits. The source event frame/time mapping and clean raw array schema were verified for all split rows. Prefix-only reconstruction succeeded on all FS-available rows: Train 1012, Validation 211, Test 321.

The team handoff defines source PKH and detected FS as retrospective full-clip event annotations. They are used only as event metadata and window boundaries. Pose coordinates, confidence masks, spike QC, interpolation, and per-pitch scale/origin are rebuilt after cropping at FS. A 1,544-pitch mutation audit changed all raw coordinates, confidence, timestamps and source frame numbers after FS; no rebuilt prefix output changed. Full-clip `frame_keep`, `interpolated`, `xy`, `xy_unsmoothed`, `pose.A`, `L_source`, scalar features and full-motion DTW arrays are not used as inputs. A prefix-local PKH/onset diagnostic is reported, while the original event marker remains the PKH→FS boundary.

The source delivery includes per-pitch raw SHA-256 values and the configured v1 raw version, but its original v1 keypoint files are absent, so the exact source files could not be byte-compared. The alternate re-extraction was not substituted. Candidate source code, configuration, logs, raw pass-through, split-approved hashes, sample IDs, resampling method, joint ordering and event mapping are internally consistent. This source byte-identity limitation remains explicit.

Seventy-eight pitches have no detected FS (Train 28, Validation 38, Test 12); they remain in the fixed split membership but are omitted from FS-cutoff analyses by observed event availability. No event positions or labels were synthesized. All 13 zone classes and both inside/outside classes remain present in eligible Train and Validation. Test targets were not parsed and Test class support was not computed.

At the time of the E0 audit no model had been fit. E1 followed after independent E0 review; its implementation and outcomes are recorded below.

## E1 baseline implementation and outcome

E1 ran after independent E0 approval. B0 majority and B1 Train frequency prior were computed separately from their deterministic hard predictions; B0 does not claim calibrated probabilities, while B1 stores empirical Train probabilities. B2 context-only multinomial logistic ran once on the full Train/Validation cohort and again on the exact detected-FS cohort used for the paired duration comparison. B2 context+duration and B3 duration-only used this same FS-eligible cohort. The model matrix covers both the 13 fixed Savant zones and recorded inside/outside.

The data source exposed context allowlist fields `balls, strikes, outs_when_up, inning, stand, p_throws, inning_topbot`. Allowlisted fields unavailable in `labels_context.csv` were omitted and logged: `on_1b, on_2b, on_3b, home_score, away_score, bat_score, fld_score`. `pitch_type`, IDs, target columns, results, location, event-derived motion variables and unrestricted label-table columns were not model features. Numeric imputation/scaling and categorical levels were fit on Train for each condition, then applied to Validation. Test targets and Test predictions remain unused.

`scikit-learn` is absent from the available local environments. The multinomial logistic baseline therefore uses a deterministic NumPy damped-Newton solver with reference-class softmax, mean cross-entropy plus L2 penalty `1e-3`, 3,000 iteration cap and gradient tolerance `1e-6`. Gradient and Hessian finite-difference tests passed. A separate SciPy L-BFGS-B comparison on deterministic synthetic input differed by maximum absolute probability `1.61e-09`; the verification is marked `SYNTHETIC — NOT SCIENTIFIC RESULTS` in `e1_solver_validation.json`. Solver convergence is recorded per fit; any non-converged fit is marked failed and its metrics are diagnostic only.

The PKH→FS duration is derived only from the fixed source event times. The detected FS and source PKH are retrospective event annotations, so duration-only and C+duration are explicitly retrospective prediction baselines. C vs C+duration uses the same pitch IDs and Validation games. `paired_comparisons.csv` contains descriptive pitch-level metric deltas and paired per-game differences; it is not a significance test.

E1 execution status: `PASSED`. Model-target-input fits completed: 16/16; validation metric rows: 16; Test target values parsed: 0; Test predictions: 0.

## E3 predeclared protocol (before any E3 model fit)

`configs/default.yaml:e3` fixes the E3 model matrix and budgets: ten classifiers across D/D+ and two targets (40 fits), seed 42, 32-step Train-only DTW template, 64 deterministic medoid candidates, two DBA updates, and full Train×Validation distance matrices without sampling. Q03 is capped at 300 candidate shapelets, at most 20 retained, maximum length 16, one-minute transform cap, two-minute estimator time contract, and a single-thread 100-tree probability-capable RandomForest. Q04 uses 1,008 MiniRocket kernels with fixed `RidgeClassifier(alpha=1.0)` and no probability/log-loss output. Q05–Q10 use CPU PyTorch, one thread, 20 fixed Train-only epochs, batch size 64, learning rate 0.001, and no internal validation split or early stopping. Q09 is explicitly a single small InceptionTime-inspired member, not the standard five-member ensemble. Q11 is outside E3; E5 implemented and validated its K_time skeleton mapping.

The runner snapshots this YAML section and its SHA-256 to `reports/e3_plan.json` before loading the E3 sequences or starting the fit matrix. Actual per-fit settings, runtime, and outcomes are stored in `e3_fit_log.csv`. The notebook has a 3,600-second execution bound. These fixed budgets are not selected from Validation performance.

The original E3 export retained only final Train loss. The fixed-config replay now saves all 480 Q05-Q10 epoch-loss rows and Notebook 04 plots them. The legacy `config_hash` is a result-sensitive run fingerprint; it can change with measured loss values. A separate deterministic `fit_config_hash` excludes measured losses and is backfilled for E3-E5 for future freeze/replay use.

### E3 probability export repair

The original E3 predictions CSV assigned probability column names from sample-row position, which left the available class probability vectors incomplete. The aggregate metrics had been computed from in-memory probabilities before export. The same fixed 40-condition D/D+ matrix was rerun with the same approved Train/Validation inputs and seed 42. All 8,440 pitch/game/true/predicted-class rows match; the 40 aggregate metric conditions retain identical support, accuracy, macro-F1 and balanced accuracy. Twelve of 36 probability-available log-loss values differ by at most 1.2655276e-8; the amendment records a posthoc comparison tolerance of 2e-8 and every exact value. All 7,596 available probability rows now contain valid fixed-label distributions, and their exported log loss reproduces the recorded metric. Q04 remains without probabilities/log loss. All four Q03 shapelet fits completed in 64.07–64.53 seconds under the existing 120-second fit cap. The replay also produced 480 per-epoch Train-loss observations. No Test targets were parsed, predicted or scored. The legacy `config_hash` values are preserved as result-sensitive run fingerprints; 24 neural-condition fingerprints changed. Original hashes and the full replay comparison are preserved in `reports/e3_repair_amendment.json`. A deterministic `fit_config_hash` that excludes measured loss outcomes was added to E3-E5 reports. Independent review approved the repair with amendment on 2026-11-10; E4/E5 cross-stage comparisons were revalidated within the documented tolerance.

### E4 padding-mask correction

Q05/Q06 now reapply the valid-frame mask after each convolution and activation so padded intermediate values cannot flow back into observed frames. The original 12 Q05/Q06 E4 fits were replaced by fixed-setting replays; Q07/Q08 packed-sequence results were retained. A regression test checks padding-value and padding-length invariance. Independent review approved the corrected E4 evidence before E5.


### E6 selection timing and freeze

README sections 7.1–7.2 originally state the primary macro-F1 metric, secondary log loss, paired pitch comparisons, game-cluster uncertainty, baseline/per-zone review, feasibility/leakage checks, and a multi-seed neural stability check. No `selection_rules.yaml` or numeric acceptance threshold existed before E1–E5 Validation scores were observed. The new E6 rules file was written afterward as an operational selection procedure, explicitly marked posthoc; it does not claim preregistration. All seven P01–P07 pairs are reported on identical pitch IDs, with 10,000 whole-game resamples per row. QC-only and padding-only Q06 controls are separate; the former uses confidence/QC masks, the latter only valid-frame length. Three-seed NN diagnostics select the per-target top E5 Q06/Q07 condition by already observed Validation macro-F1, so they are exploratory. Matched D/D+, D_matched/R_time, and R_time/K_time model/input pairs are all included in the frozen E7 candidates. The lock is pending independent review; no Test target values were read.
