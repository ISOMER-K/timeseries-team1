"""코드 통일 확인 (2026-12-11): 기존 납품 폴더(A)와 v11 코드로 다시 만든 폴더(B)를 비교한다.
사용법: python3 preprocessing/fmpt_v11_unify_compare.py <A> <B> [class_rename e.g. SL:ST]
비교: pitch_table 핵심 열 · scalar feature · 32점 shape · 실제 시간 shape · DTW shape · contract 행렬(npz/csv) · 투구 집합.
"""
import sys, hashlib
from pathlib import Path
import numpy as np, pandas as pd
A, B = Path(sys.argv[1]), Path(sys.argv[2])
ren = dict(x.split(":") for x in sys.argv[3].split(",")) if len(sys.argv) > 3 else {}
out = []
def p(s): out.append(s); print(s)

pa, pb = pd.read_csv(A / "pitch_table.csv"), pd.read_csv(B / "pitch_table.csv")
p(f"pitch_table rows A {len(pa)} B {len(pb)}; same video_ids: {set(pa.video_id) == set(pb.video_id)}")
pa["pitch_class"] = pa.pitch_class.replace(ren)
key = ["split", "pitch_class", "bank_included", "final_stage", "include_main", "include_sens_all", "include_sens_causal",
       "include_sens_plant", "include_sens_rescued", "include_sens_no_height", "fs_method", "d_fs_br_ms", "fs_ankle_height"]
m = pa.merge(pb, on="video_id", suffixes=("_a", "_b"))
for k in key:
    if f"{k}_a" not in m: p(f"  {k}: missing"); continue
    a, b = m[f"{k}_a"], m[f"{k}_b"]
    eq = (a == b) | (a.isna() & b.isna())
    if a.dtype.kind == "f": eq = eq | np.isclose(a.astype(float), b.astype(float), equal_nan=True)
    p(f"  {k}: mismatches {int((~eq).sum())}")
only_a = [c for c in pa.columns if c not in pb.columns]; only_b = [c for c in pb.columns if c not in pa.columns]
p(f"  columns only in A: {only_a}  only in B: {only_b}")

sa, sb = pd.read_csv(A / "features/fmpt_c9_scalar.csv"), pd.read_csv(B / "features/fmpt_c9_scalar.csv")
num = [c for c in sa.columns if c in sb.columns and sa[c].dtype.kind == "f"]
ms = sa.merge(sb, on="video_id", suffixes=("_a", "_b"))
mx = max((np.nanmax(np.abs(ms[f"{c}_a"] - ms[f"{c}_b"])) if ms[f"{c}_a"].notna().any() else 0) for c in num)
nanmis = sum(int((ms[f"{c}_a"].isna() != ms[f"{c}_b"].isna()).sum()) for c in num)
p(f"scalar: rows A {len(sa)} B {len(sb)} common {len(ms)}; {len(num)} numeric cols; max |diff| {mx:.3g}; NaN-pattern mismatches {nanmis}")

for f in ["fmpt_c9_shape.npz", "fmpt_c9_shape_abs_time.npz", "fmpt_c9_shape_dtw.npz", "fmpt_c9_framewise.npz"]:
    if not (A / "features" / f).exists() or not (B / "features" / f).exists(): p(f"{f}: missing"); continue
    da, db = np.load(A / "features" / f, allow_pickle=True), np.load(B / "features" / f, allow_pickle=True)
    if "video_id" not in da.files: p(f"{f}: keys {da.files}"); continue
    ia = {v: i for i, v in enumerate(da["video_id"])}; ib = {v: i for i, v in enumerate(db["video_id"])}
    com = sorted(set(ia) & set(ib)); xa = da["X"][[ia[v] for v in com]].astype(float); xb = db["X"][[ib[v] for v in com]].astype(float)
    d = np.nanmax(np.abs(xa - xb)) if np.isfinite(xa).any() else 0
    p(f"{f}: ids A {len(ia)} B {len(ib)} common {len(com)}; max |diff| {d:.3g}; NaN mismatches {int((np.isnan(xa) != np.isnan(xb)).sum())}")

def h(path): return hashlib.sha256(path.read_bytes()).hexdigest()[:12]
for sub in ["contract/matrices", "contract/matrices_C9_pkh_br", "contract/matrices_A8_pkh_fs", "contract/matrices_A8_pkh_br"]:
    da, db = A / sub, B / sub
    if not da.exists(): continue
    fa = sorted(x.relative_to(da) for x in da.rglob("*") if x.is_file()); fb = sorted(x.relative_to(db) for x in db.rglob("*") if x.is_file()) if db.exists() else []
    same = diff = 0; dl = []
    for r in fa:
        if r not in fb: dl.append(f"missing {r}"); continue
        x, y = da / r, db / r
        if h(x) == h(y): same += 1; continue
        if r.suffix == ".npz":
            a, b = np.load(x, allow_pickle=True), np.load(y, allow_pickle=True); ok = set(a.files) == set(b.files)
            for k in a.files:
                if not ok: break
                u, v = a[k], b[k]
                if u.dtype.kind in "fc": ok = u.shape == v.shape and np.allclose(u, v, equal_nan=True, atol=1e-9)
                else: ok = u.shape == v.shape and (np.array(u).astype(str) == np.array(v).astype(str)).all() if not ren else u.shape == v.shape
            (same := same + 1) if ok else (dl.append(str(r)))
        elif r.suffix == ".csv":
            a, b = pd.read_csv(x), pd.read_csv(y)
            for c in a.columns:
                if a[c].dtype == object: a[c] = a[c].replace(ren)
            try: pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12, check_dtype=False); same += 1
            except AssertionError as e: dl.append(f"{r}: {str(e).splitlines()[0][:120]}")
        else: dl.append(f"{r} (bytes differ)")
    p(f"{sub}: files A {len(fa)} B {len(fb)}; equal {same}; differ {len(dl)}")
    for x in dl[:8]: p(f"    {x}")
(B / "qc").mkdir(exist_ok=True)
Path(sys.argv[2], "qc", "v11_unify_compare.txt").write_text(f"A={A}\nB={B}\nrename={ren}\n" + "\n".join(out) + "\n")
