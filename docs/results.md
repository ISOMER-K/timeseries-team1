# Saved Results

[English](results.md) | [한국어](results_KR.md)

This table was reconstructed from the team's saved evaluation CSVs. It does not represent retraining or a new test evaluation during repository integration.

| Comparison | Test pitches | B1 context | P2 two poses | P4 trajectory + timing [95% CI] |
| --- | ---: | ---: | ---: | ---: |
| Darvish FF vs ST | 232 | 0.55 | 0.78 | 0.90 [0.85, 0.95] |
| Darvish FF vs SL | 120 | 0.67 | 0.72 | 0.77 [0.64, 0.89] |
| Darvish ST vs SL | 105 | 0.58 | 0.67 | 0.76 [0.68, 0.83] |
| Cueto FF vs SL | 62 | 0.53 | 0.60 | 0.82 [0.74, 0.90] |
| Cueto FF vs SI | 48 | 0.74 | 0.58 | 0.61 [0.47, 0.77] |
| Cueto SL vs SI | 50 | 0.59 | 0.64 | 0.78 [0.67, 0.91] |

Inputs are compared on the same test pitches within each pitch pair. P4 intervals come from the original game-bootstrap reports. A difference between the displayed AUCs alone does not establish a significant paired difference; consult the original `deltas` and paired reports.

RQ1/RQ2 use C9; the saved primary RQ3 ladders default to A8. A mean pose difference and improved prediction on unseen games are separate research questions. Cueto FF–SI has a lower P4 AUC than context-only B1 in this table.

## Original Sources

- Darvish FF–ST: `fmpt/modeling/reports/darvish_v9/game_norm/test/test_ladder.csv`, `comp=ff_st`.
- Darvish FF–SL: `fmpt/modeling/reports/darvish_v9/ff_sl_resplit/test/test_ladder.csv`, `arm=normalised`.
- Four remaining comparisons: `fmpt/modeling/reports/multi_v3/<comparison>/core/test/ladder_norm.csv`.
- [Final RQ1/RQ2 training-game analysis, Korean](fmpt/rq1_rq2.md).
- [Full original RQ3 report, Korean](../fmpt/modeling/reports/multi_v3/README.md).

Original reports also contain earlier versions, exploratory follow-ups, and interpretations written at the time. Those records are preserved. Current paths and validation scope are described in the [integration record](integration/README.md).
