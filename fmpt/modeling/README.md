# FMPT RQ3 Modeling

[English](README.md) | [한국어](README_KR.md)

`darvish_v9/` contains Darvish FF–ST/FF–SL input-ladder comparisons and follow-ups. `multi/` reuses that code for Darvish ST–SL and three Cueto pitch pairs. `reports/` preserves the original plans, locks, and evaluation CSVs.

The primary ladder is B0 (frequency baseline), B1 (context), P1 (FS pose), P2 (PKH+FS poses), P3 (add the intermediate trajectory), P4 (add actual duration), and P4+B1. The saved main comparisons default to A8. Preprocessing M1–M5 and modeling P1–P4 use different stage labels; consult `common.RUNG_MATRIX` and `multi.data.RUNG_M`.

## Saved Results

Run `python -m fmpt report` from repository root for an overview without external input loading.

- [Six-comparison source report, Korean](reports/multi_v3/README.md)
- [Final additional Darvish models, Korean](reports/darvish_v9/final/README.md)
- [Final resplit criteria](reports/splits/SPLIT_CRITERIA.md)

## Original Execution Stages

`val` selects settings within training games, evaluates validation, and writes locks. `test` refits on train+validation with the frozen settings and evaluates test. Examples:

```powershell
# After preparing external inputs and a separate experiment output setup
python fmpt/modeling/darvish_v9/run_validation.py
python fmpt/modeling/darvish_v9/run_test.py
python fmpt/modeling/multi/run_core.py cueto_ff_sl val
python fmpt/modeling/multi/run_core.py cueto_ff_sl test
```

Saved test runs include repeat-execution guards and stop when rerun in the same report directory. Those research runs were not repeated for repository integration. Dependencies are in `requirements.txt`; input paths and stage order are in the [reproduction guide](../../docs/reproduction.md).

`legacy_splits/` contains earlier Darvish FF–ST split builders. They were moved out of the initial FML directory because their target is pitch type. Configure their inputs with `FMPT_SPLIT_ARCHIVE` and `FMPT_RAW_MANIFEST` where needed.
