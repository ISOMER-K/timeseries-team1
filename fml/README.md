# Preserved FML Code

[English](README.md) | [한국어](README_KR.md)

FML (From Motion to Location) is the earlier study of pitching motion and the ball's final arrival location. Zone, inside/outside, and location-association/prediction code is grouped here separately from FMPT pitch-type classification.

- `analysis/`: RQ1/RQ2 and pitcher follow-ups from `jihye`, plus `rq3_modeling/` from `cm`.
- `preprocess/`: initial preprocessing code, settings, and tests.
- `preprocessing/`: later FML preprocessing and feature code preserved on `yjh`.
- `timeseries_pipeline/`, `configs/`: the shared execution framework from `cm`, including its original incomplete FML-adapter and blocking conditions.
- `results/`: the RQ3 explanatory notebook and input guide from `kdh`.

Nested READMEs and archived code retain their historical paths and dataset versions. This directory preserves available code and research records. Missing FML implementations and all historical experiments were not reconstructed or revalidated. Current FMPT execution is independent of this directory.

Darvish FF–ST split builders formerly inside the initial FML directory are now in `../fmpt/modeling/legacy_splits/`. Original versions are identified by the [source manifest](../docs/integration/source_files.csv).
