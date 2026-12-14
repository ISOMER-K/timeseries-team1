# FMPT Code Guide

[English](README.md) | [한국어](README_KR.md)

The study distinguishes pitch types from the same pitcher using PKH→FS 2D pose. Final comparisons are Darvish FF–ST, FF–SL, ST–SL and Cueto FF–SL, FF–SI, SL–SI. Original ST and SL labels remain distinct. In the older v9 FF–ST delivery, `pitch_class=SL` denoted the sweeper; its original source label is ST.

| Directory | Contents |
| --- | --- |
| `preprocessing/` | Unified v11 preprocessing and feature code from `yjh` |
| `env/` | Pitcher-specific settings for the unified code |
| `experiments/` | FS review, affine, quality, and alignment experiments supporting method choices |
| `verification/` | Contributor-supplied v9/v10 versus v11 comparison scripts and records |
| `preprocessing_replay/` | Snapshots used after the final resplits |
| `analysis/` | Final RQ1/RQ2 and context analyses, assignments, and results from `jihye` |
| `modeling/` | RQ3, diagnostics, reports, and plotting scripts from `cm` |

Example for the unified code, from repository root:

```powershell
python fmpt/preprocessing/run_pipeline.py fmpt/preprocessing/config_yu_darvish_fmpt_v6.yaml --only 1 2 4 3
```

This command requires the actual input files. See the [original English submission guide](../docs/fmpt/preprocessing_source/README_ai_en.md) for the complete unified workflow and the [reproduction guide](../docs/reproduction.md) for path changes and final-split differences. The zero-difference results in [verification](verification/) are saved contributor records; the external-data comparison was not rerun during integration.
