"""Darvish FMPT v9 RQ3 — shared loading, model, metrics, bootstrap.

Plan: docs/fmpt_darvish_rq3_modeling_plan_ko.md (Notion "연구 설계와 실험 방법" 8.1).
All transforms (imputer, scaler) are fit inside the sklearn Pipeline on training rows only.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, f1_score, log_loss,
                             roc_auc_score)
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("FMPT_DATA_ROOT", str(REPO / "data"))).expanduser().resolve()
DATA = DATA_ROOT / "extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final"
OUT = REPO / "fmpt/modeling/reports/darvish_v9"

COMPS = {  # comparison -> (folder, main subset column)
    "ff_st": ("ff_vs_st", "include_main"),
    "ff_sl": ("ff_vs_sl", "include_main_same_season"),
}
DISPLAY = {"ff_st": "FF vs ST (sweeper)", "ff_sl": "FF vs SL (slider, 2019–23)"}
RUNGS = ["B0", "B1", "P1", "P2", "P3", "P4", "P4+B1"]
RUNG_MATRIX = {"P1": "M1", "P2": "M2", "P3": "M4", "P4": "M5"}
BANK_DIR = {"C9": "matrices", "A8": "matrices_A8_pkh_fs"}
CTX_COLS = ["balls", "strikes", "inning_num", "inning_top", "batter_R", "outs_pre",
            "on_1b_pre", "on_2b_pre", "on_3b_pre", "score_diff_pitcher_team"]
C_GRID = np.logspace(-3, 2, 11)
SEED = 20261201
N_BOOT = 2000
MID = slice(11, 23)  # phases 11..22 (0-indexed) = middle third, fixed before looking at val
C9_NAMES = ["throw_elbow_angle", "glove_elbow_angle", "throw_shoulder_angle",
            "glove_shoulder_angle", "back_hip_angle", "lead_hip_angle",
            "back_knee_angle", "lead_knee_angle", "throw_wrist_pelvis_dist"]

# Columns that must never reach a model (features/NOT_model_inputs.txt + QC/extraction meta)
def forbidden_columns():
    """Load the delivery-specific exclusions only when model inputs are used."""
    source = DATA / "ff_vs_st/features/NOT_model_inputs.txt"
    return set(source.read_text(encoding="utf-8").split()[1:]) | {
        "delivery_style_proxy", "d_fs_br_ms", "fs_method", "timing_pkh_to_fs_frames"}


def comp_dir(comp: str) -> Path:
    return DATA / COMPS[comp][0]


def uid_table(comp: str, bank: str = "C9") -> pd.DataFrame:
    d = comp_dir(comp) / "contract" / BANK_DIR[bank]
    u = pd.read_csv(d / "uid_order.csv")
    scal = pd.read_csv(comp_dir(comp) / "features/fmpt_c9_scalar.csv", usecols=["video_id", "season"])
    u = u.merge(scal, on="video_id", how="left", validate="one_to_one")
    ctx = context(comp)
    u = u.merge(ctx, on="video_id", how="left", validate="one_to_one")
    return u


def context(comp: str) -> pd.DataFrame:
    c = pd.read_csv(comp_dir(comp) / "features/pitch_context_M0b_full.csv")
    c["inning_top"] = (c.inning_half.astype(str).str.lower() == "top").astype(float)
    c["batter_R"] = (c.batter_side.astype(str).str.upper() == "R").astype(float)
    return c[["video_id", *CTX_COLS, "delivery_style_proxy"]]


def matrix(comp: str, bank: str, rung: str) -> tuple[np.ndarray, list[str]]:
    d = comp_dir(comp) / "contract" / BANK_DIR[bank]
    man = d / "representation_manifest.json"
    if not man.exists():
        man = comp_dir(comp) / "contract/representation_manifest.json"
    cols_all = json.load(open(man))["columns"]
    if rung == "B1":
        u = uid_table(comp, bank)
        return u[CTX_COLS].to_numpy(float), CTX_COLS
    if rung == "P4+B1":
        X, c = matrix(comp, bank, "P4")
        Xc, cc = matrix(comp, bank, "B1")
        return np.hstack([X, Xc]), c + cc
    m = RUNG_MATRIX[rung]
    X = np.load(d / f"X_{m}.npy")
    cols = cols_all[m]
    assert X.shape[1] == len(cols)
    bad = forbidden_columns() & set(cols)
    assert not bad, f"forbidden columns in {rung}: {bad}"
    return X, cols


def model(C: float):
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(C=C, class_weight="balanced", max_iter=5000))


def tune_C(X, y, groups, seed=SEED):
    """Pick C by StratifiedGroupKFold(5) mean AUC on training games only."""
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = list(cv.split(X, y, groups))
    scores = []
    for C in C_GRID:
        s = []
        for tr, te in folds:
            p = model(C).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
            s.append(roc_auc_score(y[te], p))
        scores.append(np.mean(s))
    i = int(np.argmax(scores))
    return float(C_GRID[i]), float(scores[i]), [float(v) for v in scores]


def metrics(y, p) -> dict:
    yhat = (p >= 0.5).astype(int)
    return {"auc": roc_auc_score(y, p) if len(np.unique(y)) > 1 else np.nan,
            "ba": balanced_accuracy_score(y, yhat),
            "f1_macro": f1_score(y, yhat, average="macro"),
            "logloss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6), labels=[0, 1]),
            "n": int(len(y)), "n_pos": int(y.sum())}


def game_bootstrap(y, preds: dict, games, pairs, n_boot=N_BOOT, seed=SEED):
    """Game-level (cluster) paired bootstrap of AUC per model and AUC differences.

    preds: name -> prob array on the same eval rows. pairs: list of (a, b) meaning AUC[a] - AUC[b].
    """
    rng = np.random.default_rng(seed)
    ug = np.unique(games)
    idx_by_g = {g: np.flatnonzero(games == g) for g in ug}
    names = list(preds)
    auc_b = {k: [] for k in names}
    for _ in range(n_boot):
        gs = rng.choice(ug, size=len(ug), replace=True)
        idx = np.concatenate([idx_by_g[g] for g in gs])
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        for k in names:
            auc_b[k].append(roc_auc_score(yy, preds[k][idx]))
    auc_b = {k: np.asarray(v) for k, v in auc_b.items()}
    point = {k: roc_auc_score(y, preds[k]) for k in names}
    rows = [{"model": k, "auc": point[k], "lo": np.percentile(auc_b[k], 2.5),
             "hi": np.percentile(auc_b[k], 97.5)} for k in names]
    drows = []
    for a, b in pairs:
        d = auc_b[a] - auc_b[b]
        drows.append({"a": a, "b": b, "delta_auc": point[a] - point[b],
                      "lo": np.percentile(d, 2.5), "hi": np.percentile(d, 97.5),
                      "p_le0": float(np.mean(d <= 0))})
    return pd.DataFrame(rows), pd.DataFrame(drows)


PAIRS = [("B1", "B0"), ("P1", "B1"), ("P2", "P1"), ("P3", "P2"), ("P4", "P3"),
         ("P4+B1", "P4"), ("P2", "B1"), ("P4", "B1")]


def shape(comp: str, kind: str = "fmpt_c9_shape.npz", sub: str = "features") -> tuple[np.ndarray, np.ndarray]:
    z = np.load(comp_dir(comp) / sub / kind, allow_pickle=True)
    return z["X"].astype(float), z["video_id"]


def shape_aligned(comp: str, u: pd.DataFrame, kind: str = "fmpt_c9_shape.npz", sub: str = "features") -> np.ndarray:
    """Shape array reordered to match u.video_id (npz row order differs from uid_order)."""
    S, vid = shape(comp, kind, sub)
    pos = pd.Series(np.arange(len(vid)), index=vid)
    assert pos.index.is_unique and set(u.video_id) <= set(vid)
    return S[pos.loc[u.video_id].to_numpy()]


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
