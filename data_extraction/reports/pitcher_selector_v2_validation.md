# Pitcher Selector v2 Validation

- Offline artifacts processed: 20 videos; Raw pose frames 6,384.
- Frame decisions: KEEP=0, REVIEW=6,384, DROP=0.
- Raw frame/PTS alignment: 100.0%/100.0%.
- Shot-local detector tracks: 4,061; selected/review shots: 0/22; cut reset checks passed: True.
- Historical legacy/optimized 20-video medians: 192.017/186.016 s, throughput change 3.23%. These are prior GPU extraction runs, not selector v2 timings.
- Joint-valid samples: 105,134/108,528 (96.9%); this is a geometric/QC mask count, not a pitcher-identity accuracy measure.
- Raw Pose and detector source hashes unchanged: True.
- Pitcher identity accuracy, wrong-person reduction, pitch-shot recall, PCK, and GPU throughput: unavailable; this environment has no human-labeled identity subset and no CUDA inference was run.
- The selector evaluates all detector tracks and uses only existing Raw Pose to score the already observed candidate. If a top-two candidate lacks pose evidence, it stays REVIEW. No candidate was promoted to KEEP without an independent human identity adjudication.
- Legacy/optimized benchmark values are historical baseline values only; this offline run is not an end-to-end timing comparison.
- Large-scale extraction decision: **NO-GO** until the regression cases are visually labeled and selective top-two ViTPose evidence is measured on the remote RTX 5070 Ti environment.

## Regression-case screening

| Case | Raw frames | KEEP/REVIEW/DROP | Scene cuts | Track reset | Screening result |
|---|---:|---:|---:|---|---|
| Farmer | 360 | 0/360/0 | 0 | True | REVIEW; visual identity remains unadjudicated |
| Ricky Nolasco | 225 | 0/225/0 | 0 | True | REVIEW; visual identity remains unadjudicated |
| José Quintana | 284 | 0/284/0 | 1 | True | REVIEW; visual identity remains unadjudicated |
| Steven Matz | 357 | 0/357/0 | 0 | True | REVIEW; visual identity remains unadjudicated |
