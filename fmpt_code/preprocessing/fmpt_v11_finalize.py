"""[v9 복사본 2026-11-27] fmpt_v8_finalize.py 와 같은 로직 + FF vs SL(slider) 지원: 표기를 원본 구종(pitch_type_raw)으로 정하고
(FF → "FF (four-seam)", ST → "ST (sweeper; SL class)", SL → "SL (slider)"), pitch_table 의 include_main_same_season ·
include_main_same_game 열(있으면)도 모든 uid_order 에 붙인다.

v8 결과 묶음 마무리 (fmpt_variants.py 다음에 실행) — v8 폴더 안의 파일만 바꾼다 (v7 은 그대로).

1. ST(sweeper) 표기: pitch_table · uid_order 들 · label_mapping 에 `pitch_type_display` 추가
   (pitch_class 값 'SL' 은 코드 호환을 위해 그대로 두고, 사람이 읽는 이름을 'ST (sweeper; SL class)' 로 붙인다).
2. 통구간 표본 열: pitch_table 에 include_brwin_C9 · include_brwin_A8 · brwin_stage_C9 · brwin_stage_A8 ·
   include_both_windows (= 메인 PKH→FS 와 통구간 C9 · A8 에 모두 들어간 투구; 구간 비교는 이 같은 투구로).
   모든 matrices*/uid_order.csv 에도 include_both_windows · pitch_type_display 추가.
3. 변형 feature registry (features/variants/variants_registry.csv) · 읽기 예시 (contract/reader_variants_example.py).

사용법: python preprocessing/fmpt_v8_finalize.py <v8_delivery>
"""
"""[v11 복사본 2026-12-07] 위 v10/v9 와 같은 로직. 다른 점: 환경변수 FMPT_CLASSES="class0,class1" (기본 "FF,SL") 로 class 이름을 받음
  (Cueto FF vs SI · SL vs SI 용). 기본값이면 원본과 결과가 같다.
"""
import os as _os
_CL = _os.environ.get("FMPT_CLASSES", "FF,SL").split(","); C0, C1 = _CL[0], _CL[1]   # v11: class0 = 0, class1 = 1

import sys, json
from pathlib import Path
import numpy as np, pandas as pd

D = Path(sys.argv[1]); C = D / "contract"; FV = D / "features/variants"
RAWDISP = {"FF": "FF (four-seam)", "ST": "ST (sweeper; SL class)", "SL": "SL (slider)", "SI": "SI (sinker)", "FC": "FC (cutter)"}

PT = pd.read_csv(D / "pitch_table.csv")
assert set(PT.pitch_class.unique()) <= {C0, C1} and PT.loc[PT.pitch_class.eq(C1), "pitch_type_raw"].nunique() == 1
if "ST" in (C0, C1): RAWDISP["ST"] = "ST (sweeper)"   # v11: ST 를 자기 class 로 쓰는 비교 (ST vs SL)
PT["pitch_type_display"] = PT.pitch_type_raw.map(RAWDISP)
for s in ["C9", "A8"]:
    u = pd.read_csv(C / f"matrices_{s}_pkh_br/uid_order.csv")[["video_id", "stage", "include_brwin"]]
    u = u.rename(columns={"stage": f"brwin_stage_{s}", "include_brwin": f"include_brwin_{s}"})
    PT = PT.drop(columns=[c for c in u.columns if c != "video_id" and c in PT], errors="ignore").merge(u, on="video_id", how="left")
    PT[f"brwin_stage_{s}"] = PT[f"brwin_stage_{s}"].fillna("not_in_brwin_universe")
    PT[f"include_brwin_{s}"] = PT[f"include_brwin_{s}"].fillna(False).astype(bool)
PT["include_both_windows"] = PT.include_main.astype(bool) & PT.include_brwin_C9 & PT.include_brwin_A8
PT.to_csv(D / "pitch_table.csv", index=False)

PTi = PT.set_index("video_id"); both = PTi.include_both_windows
extra = [c for c in ["include_main_same_season", "include_main_same_game"] if c in PT]
for m in sorted(C.glob("matrices*/uid_order.csv")):
    u = pd.read_csv(m)
    u["pitch_type_display"] = u.video_id.map(PTi.pitch_type_display)
    u["include_both_windows"] = u.video_id.map(both).fillna(False).astype(bool)
    for c in extra:
        u[c] = u.video_id.map(PTi[c]).fillna(False).astype(bool)
    u.to_csv(m, index=False)

lm = pd.read_csv(D / "label_mapping.csv")
lm["pitch_type_display"] = lm.pitch_type_raw.map(RAWDISP).where(lm.in_fmpt_cohort.astype(bool), "(not used)")
lm.to_csv(D / "label_mapping.csv", index=False)

# registry
COORD = ("2D image-projected, origin = PKH pelvis center, unit = per-pitch torso length L (stance; else own PKH torso), "
         "y up; unsmoothed (s2 xy_unsmoothed) — same as B안 C9")
DEF = {
 "throw_elbow_angle": ("interior angle at throw_elbow (throw_shoulder–elbow–wrist), 2D, 0–180", "deg"),
 "glove_elbow_angle": ("interior angle at glove_elbow (glove_shoulder–elbow–wrist), 2D, 0–180", "deg"),
 "throw_shoulder_angle": ("interior angle at throw_shoulder (throw_elbow–throw_shoulder–back_hip), 2D, 0–180", "deg"),
 "glove_shoulder_angle": ("interior angle at glove_shoulder (glove_elbow–glove_shoulder–lead_hip), 2D, 0–180", "deg"),
 "back_hip_angle": ("interior angle at back_hip (throw_shoulder–back_hip–back_knee), 2D, 0–180", "deg"),
 "lead_hip_angle": ("interior angle at lead_hip (glove_shoulder–lead_hip–lead_knee), 2D, 0–180", "deg"),
 "back_knee_angle": ("interior angle at back_knee (hip–knee–ankle), 2D, 0–180", "deg"),
 "lead_knee_angle": ("interior angle at lead_knee (hip–knee–ankle), 2D, 0–180", "deg"),
 "throw_wrist_pelvis_dist": ("distance throw_wrist ↔ pelvis center (mid-hips)", "L"),
 "proj_trunk_tilt_deg": ("atan2(x, y) of (shoulder center − pelvis center); 0 = vertical on screen, + = toward +x. camera-dependent (screen rotation)", "deg"),
 "bc_throw_wrist_x": ("throw_wrist x − pelvis center x of the same frame (body-centered). camera-dependent (screen position)", "L"),
 "bc_throw_wrist_y": ("throw_wrist y − pelvis center y of the same frame (body-centered). camera-dependent (screen position)", "L"),
 "shoulder_dx": ("throw_shoulder x − glove_shoulder x (screen-x shoulder separation; rotation proxy). camera-dependent", "L"),
}
WIN = {"pkh_fs": ("PKH → FS", "FS frame", "include_main (same rows/order as B안 contract/matrices)"),
       "pkh_br": ("PKH → BR*−1 frame (no FS split; includes FS→BR* arm action)", "BR*−1 frame (frame before wrist-speed peak; retrospective)",
                  "include_brwin (pkh_br universe; own coverage rule; FS QC not applied)")}
rows = []
for tag in ["A8_pkh_fs", "C9_pkh_br", "A8_pkh_br"]:
    s, w = tag.split("_", 1)
    names = list(np.load(FV / f"{tag}_shape.npz")["feature_names"])
    for n in names:
        d, unit = DEF[n]
        for blk, mod, tx in [("@start", "M2 M3 M4 M5 U", "PKH frame"), ("@end", "M1 M2 M3 M4 M5 U", WIN[w][1]),
                             ("delta_", "M3 M4 M5 U", "@end − @start"), ("phase", "M4 M5", "32-pt linear phase (phase00 = start, phase31 = end)"),
                             ("p32_mean/sd/min/max_", "U", "summary over the same 32 phase points")]:
            fid = f"{n}{blk}" if blk.startswith("@") else (f"delta_{n}" if blk == "delta_" else (f"phaseXX_{n}" if blk == "phase" else f"p32_*_{n}"))
            rows.append(dict(variant=tag, feature_set=s, window=WIN[w][0], feature_id=fid, base_feature=n, models=mod, definition=d, unit=unit,
                             time_point=tx, coordinate_system=COORD, available_at=WIN[w][1], selection_column=WIN[w][2],
                             formula_source="preprocessing/s8_features.compute_ts_features", role="comparison variant (not main)"))
    rows.append(dict(variant=tag, feature_set=s, window=WIN[w][0], feature_id="duration_ms", base_feature="duration_ms", models="M5",
                     definition="end time − PKH time", unit="ms", time_point="", coordinate_system="", available_at=WIN[w][1],
                     selection_column=WIN[w][2], formula_source="pose timestamps", role="comparison variant (not main)"))
pd.DataFrame(rows).to_csv(FV / "variants_registry.csv", index=False, encoding="utf-8-sig")

(C / "reader_variants_example.py").write_text('''"""v8 비교용 변형 feature 읽는 법. 결과 묶음 폴더에서: python contract/reader_variants_example.py
variant ∈ C9_pkh_fs (B안 메인 = contract/matrices) · A8_pkh_fs · C9_pkh_br · A8_pkh_br
subset  ∈ include_main (PKH→FS 메인) · include_brwin (통구간 표본) · include_both_windows (두 구간 공통 투구 — 구간 비교는 이걸로)
        · FF vs SL 묶음만: include_main_same_season (2019–2023, 메인 권장) · include_main_same_game (민감도)
y: class_id 0/1 — 비교마다 다름 (uid_order 의 pitch_class · class_id · pitch_type_display 확인)
"""
from pathlib import Path
import json, numpy as np, pandas as pd
C = Path(__file__).resolve().parent

def load(variant="A8_pkh_fs", model="M4", subset=None, split=None):
    d = C / ("matrices" if variant == "C9_pkh_fs" else f"matrices_{variant}")
    uid = pd.read_csv(d / "uid_order.csv"); X = np.load(d / f"X_{model}.npy")
    cols = json.load(open(d.parent / "representation_manifest.json" if variant == "C9_pkh_fs" else d / "representation_manifest.json"))["columns"][model]
    subset = subset or ("include_brwin" if variant.endswith("pkh_br") else "include_main")
    m = uid[subset].astype(bool).to_numpy().copy()
    if split: m &= uid.split.eq(split).to_numpy()
    return X[m], uid.class_id.to_numpy()[m], uid[m].reset_index(drop=True), cols

if __name__ == "__main__":
    for v in ["C9_pkh_fs", "A8_pkh_fs", "C9_pkh_br", "A8_pkh_br"]:
        for sub in [None, "include_both_windows"]:
            X, y, u, cols = load(v, "M5", sub, "train")
            print(f"{v:10s} {sub or 'default':22s} train X {X.shape} · class 1 비율 {y.mean():.3f} · 경기 {u.game_pk.nunique()} · NaN {np.isnan(X).mean():.4f}")
''', encoding="utf-8")

c = PT[PT.include_both_windows]
print("구종 표기:", PT.pitch_type_display.value_counts().to_dict())
print("include_brwin_C9", int(PT.include_brwin_C9.sum()), "A8", int(PT.include_brwin_A8.sum()), "both_windows", len(c), c.groupby(["split", "pitch_class"]).size().to_dict())
