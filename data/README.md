# External Input Data

[English](README.md) | [한국어](README_KR.md)

Final video, pose arrays, preprocessing deliveries, and checkpoints are managed externally. Use the team's exact input versions and final game assignments. Earlier Cole examples in repository history are not substitutes for final FMPT data.

RQ1/RQ2 scripts take the original delivery ZIPs as arguments. See the [analysis README](../fmpt/analysis/README.md) for filenames and commands.

RQ3 loaders expect the following layout under repository-root `data/` by default. Set `FMPT_DATA_ROOT` to the corresponding parent directory to use another location.

```text
<FMPT_DATA_ROOT>/
├─ extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final/
│  ├─ ff_vs_st/
│  └─ ff_vs_sl/
└─ work/
   ├─ darvish_v11_st_vs_sl/data/
   │  ├─ delivery/yu_darvish_fmpt_v11_st_vs_sl/
   │  └─ raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv
   └─ cueto_v3/data/
      ├─ delivery/johnny_cueto_fmpt_v3_ff_vs_sl/
      ├─ delivery/johnny_cueto_fmpt_v3_ff_vs_si/
      ├─ delivery/johnny_cueto_fmpt_v3_sl_vs_si/
      └─ raw_cueto/meta/cueto_statsapi_pitch_feed.csv
```

Preserve each delivery's `pitch_table.csv`, `features/`, `contract/matrices/`, `contract/matrices_A8_pkh_fs/`, and original representation manifests. Additional diagnostics may require source shape and variant arrays. `python -m fmpt check --require-data` checks the presence of primary modeling inputs; it does not validate every supporting experiment's schema or values.

Preprocessing follows `fmpt/preprocessing/config_*.yaml` and `fmpt/env/`. Final-resplit snapshots follow their own original `data/` layout. See the [reproduction guide](../docs/reproduction.md) for the version distinctions.

Earlier extracted examples and the Cole processed snapshot remain in original commits and source-branch history. They are excluded from the current integrated tree. Local data in the original `kdh` checkout was preserved.
