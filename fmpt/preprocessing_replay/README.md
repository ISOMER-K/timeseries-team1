# Final-Resplit Preprocessing Snapshots

[English](README.md) | [한국어](README_KR.md)

`cueto_v3/` and `darvish_v11_st_vs_sl/` preserve preprocessing code, configurations, and handoffs used by `cm` for final modeling. The preprocessing contributor's unified v11 code is in `../preprocessing/`.

These snapshots refit stage-4 interval ranges using the revised training games and regenerated stage 3 and the delivery packages. Some code, configurations, and run names differ from the unified code. They are retained as separate versions.

Each `CHANGES_v3_split_ko.md` records the original execution and sample changes. Internally, each snapshot keeps the original `preprocessing/`, `env/`, and `data/` layout. Actual data is managed outside Git. Environment files originally in `dummy/` were moved to `env/`, with the corresponding Bash source paths updated.

Complete dataset regeneration was not run during integration. Execution requires the originally delivered clean data, splits, supporting registries, and other inputs.
