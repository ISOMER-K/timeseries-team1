"""Extra models beside the locked LR ladder (same protocol as LR).

Models (all on the locked bank A8, PKH->FS):
  M7    order control: LR on key poses (M2) + order-invariant summaries of the 32 frames
  LGBM  LightGBM on P4 inputs (replaces the earlier HistGradientBoosting check)
  MR    MiniRocket (multivariate, 32 x 8 trajectory) -> standardise -> L2 LogisticRegression
  LSTM  1-layer LSTM (hidden 32) on the 32 x 8 trajectory, 5 fixed seeds, probabilities averaged

Protocol (same as the LR ladder):
  val  : hyperparameters chosen on train games only (grouped CV / early stopping on held-out
         train games), then train -> validation scores, then write extra_models/lock_extra.json
  test : refit on train+validation with locked settings, score test once (guarded)

Run:
  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_extra_models.py val
  ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/run_extra_models.py test
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from lightgbm import LGBMClassifier  # noqa: E402  (must load before torch: OpenMP clash on macOS → segfault)
import torch  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (COMPS, OUT, SEED, game_bootstrap, matrix, metrics, model,  # noqa: E402
                    sha256_json, shape_aligned, tune_C, uid_table)

BANK = "A8"
E = OUT / "extra_models"
LSTM_SEEDS = [0, 1, 2, 3, 4]
LGBM_GRID = [dict(num_leaves=nl, min_child_samples=mc, n_estimators=ne)
             for nl in (7, 15) for mc in (20, 50) for ne in (100, 300, 600)]
LGBM_FIXED = dict(learning_rate=0.03, subsample=0.8, subsample_freq=1, colsample_bytree=0.5,
                  class_weight="balanced", random_state=SEED, n_jobs=4, verbose=-1,
                  deterministic=True, force_col_wise=True)
MR_KERNELS = 10_000
LSTM_CFG = dict(hidden=32, dropout=0.2, lr=1e-3, weight_decay=1e-4, batch=64,
                max_epochs=150, patience=15)
NAMES = {"LR_P3": "LR P3 (궤적)", "LR_P4": "LR P4 (궤적+시간)", "M7": "M7 순서 없는 요약 + LR",
         "LGBM": "LightGBM (P4 입력)", "MR": "MiniRocket + LR", "LSTM": "LSTM (seed 5개 평균)"}
PAIRS = [("LR_P3", "M7"), ("LGBM", "LR_P4"), ("MR", "LR_P4"), ("LSTM", "LR_P4"), ("MR", "LSTM")]


# ---------------------------------------------------------------- data
def load(comp):
    u = uid_table(comp, BANK)
    sub = COMPS[comp][1]
    m = u[sub].astype(bool).to_numpy()
    S = shape_aligned(comp, u, "A8_pkh_fs_shape.npz", "features/variants")  # (n, 32, 8)
    return dict(u=u, y=u.class_id.to_numpy(), g=u.game_pk.to_numpy(), S=S,
                tr=m & (u.split == "train").to_numpy(),
                va=m & (u.split == "validation").to_numpy(),
                te=m & (u.split == "test").to_numpy())


def m7_features(comp, S):
    X2, _ = matrix(comp, BANK, "P2")
    with np.errstate(all="ignore"):
        summ = [np.nanmean(S, 1), np.nanstd(S, 1), np.nanmin(S, 1), np.nanmax(S, 1),
                *[np.nanpercentile(S, q, axis=1) for q in (25, 50, 75)]]
    return np.hstack([X2, *summ])


def seq_standardise(S, fit):
    mu = np.nanmean(S[fit], axis=(0, 1))
    sd = np.nanstd(S[fit], axis=(0, 1)) + 1e-8
    Z = (S - mu) / sd
    return np.nan_to_num(Z, nan=0.0).astype(np.float32)


def folds(y, g, mask):
    idx = np.flatnonzero(mask)
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    return [(idx[a], idx[b]) for a, b in cv.split(idx, y[idx], g[idx])]


# ---------------------------------------------------------------- LightGBM
def lgbm_tune(X, y, g, fit):
    fs = folds(y, g, fit)
    best, rows = None, []
    for p in LGBM_GRID:
        s = np.mean([roc_auc_score(y[b], LGBMClassifier(**LGBM_FIXED, **p).fit(X[a], y[a]).predict_proba(X[b])[:, 1])
                     for a, b in fs])
        rows.append({**p, "cv_auc": s})
        if best is None or s > best[1]:
            best = (p, s)
    return best[0], best[1], rows


# ---------------------------------------------------------------- MiniRocket
def minirocket(S, fit, seed=SEED):
    from aeon.transformations.collection.convolution_based import MiniRocket
    Z = seq_standardise(S, fit).transpose(0, 2, 1).astype(np.float64)  # (n, channels, length)
    mr = MiniRocket(n_kernels=MR_KERNELS, random_state=seed).fit(Z[fit])  # label-free fit
    return np.asarray(mr.transform(Z), dtype=np.float32)


# ---------------------------------------------------------------- LSTM
class Net(torch.nn.Module):
    def __init__(self, n_in, hidden, dropout):
        super().__init__()
        self.lstm = torch.nn.LSTM(n_in, hidden, batch_first=True)
        self.drop = torch.nn.Dropout(dropout)
        self.fc = torch.nn.Linear(2 * hidden, 1)

    def forward(self, x):
        h, (hn, _) = self.lstm(x)
        z = torch.cat([hn[-1], h.mean(1)], dim=1)
        return self.fc(self.drop(z)).squeeze(1)


def _seed(s):
    torch.manual_seed(s)
    np.random.seed(s)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def lstm_train(Z, y, tr_idx, es_idx=None, epochs=None, seed=0):
    """Early stopping on es_idx (AUC) when given; otherwise train exactly `epochs`."""
    _seed(seed)
    c = LSTM_CFG
    net = Net(Z.shape[2], c["hidden"], c["dropout"])
    opt = torch.optim.Adam(net.parameters(), lr=c["lr"], weight_decay=c["weight_decay"])
    ytr = y[tr_idx]
    lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((ytr == 0).sum() / max((ytr == 1).sum(), 1), dtype=torch.float32))
    Xt, Yt = torch.from_numpy(Z[tr_idx]), torch.from_numpy(ytr.astype(np.float32))
    gen = torch.Generator().manual_seed(seed)
    best, best_ep, best_state, wait = -1, 0, None, 0
    n_ep = epochs if epochs is not None else c["max_epochs"]
    for ep in range(1, n_ep + 1):
        net.train()
        perm = torch.randperm(len(Xt), generator=gen)
        for i in range(0, len(perm), c["batch"]):
            b = perm[i:i + c["batch"]]
            opt.zero_grad()
            lossf(net(Xt[b]), Yt[b]).backward()
            opt.step()
        if es_idx is not None:
            a = roc_auc_score(y[es_idx], lstm_predict(net, Z[es_idx]))
            if a > best + 1e-4:
                best, best_ep, wait = a, ep, 0
                best_state = {k: v.clone() for k, v in net.state_dict().items()}
            else:
                wait += 1
                if wait >= c["patience"]:
                    break
    if es_idx is not None:
        net.load_state_dict(best_state)
    return net, best_ep, best


def lstm_predict(net, Z):
    net.eval()
    with torch.no_grad():
        return torch.sigmoid(net(torch.from_numpy(Z))).numpy()


# ---------------------------------------------------------------- stages
def lr_pred(comp, d, rung, C, fit, ev):
    X, _ = matrix(comp, BANK, rung)
    return model(C).fit(X[fit], d["y"][fit]).predict_proba(X[ev])[:, 1]


def run_val():
    if (E / "test" / "STARTED").exists():
        sys.exit("extra-model test already started; validation/lock is frozen.")
    E.mkdir(parents=True, exist_ok=True)
    lock_main = json.loads((OUT / "lock.json").read_text())
    assert lock_main["bank"] == BANK
    out_tab, out_d, settings, log = [], [], {}, []
    for comp in COMPS:
        d = load(comp)
        y, g, tr, va = d["y"], d["g"], d["tr"], d["va"]
        st = settings[comp] = {}
        preds = {"LR_P3": lr_pred(comp, d, "P3", lock_main["C"][f"{comp}|P3"], tr, va),
                 "LR_P4": lr_pred(comp, d, "P4", lock_main["C"][f"{comp}|P4"], tr, va)}
        # M7
        X7 = m7_features(comp, d["S"])
        C7, s7, _ = tune_C(X7[tr], y[tr], g[tr])
        st["M7"] = {"C": C7, "cv_auc": s7, "n_features": X7.shape[1]}
        preds["M7"] = model(C7).fit(X7[tr], y[tr]).predict_proba(X7[va])[:, 1]
        # LightGBM
        X4, _ = matrix(comp, BANK, "P4")
        p, s, grid = lgbm_tune(X4, y, g, tr)
        st["LGBM"] = {"params": p, "cv_auc": s}
        pd.DataFrame(grid).to_csv(E / f"lgbm_grid_{comp}.csv", index=False)
        preds["LGBM"] = LGBMClassifier(**LGBM_FIXED, **p).fit(X4[tr], y[tr]).predict_proba(X4[va])[:, 1]
        # MiniRocket (transform fit on train only, label-free)
        F = minirocket(d["S"], tr)
        Cm, sm, _ = tune_C(F[tr], y[tr], g[tr])
        st["MR"] = {"C": Cm, "cv_auc": sm, "n_kernels": MR_KERNELS, "n_features": F.shape[1]}
        preds["MR"] = model(Cm).fit(F[tr], y[tr]).predict_proba(F[va])[:, 1]
        # LSTM: early stopping on held-out train games (first grouped fold), 5 seeds
        Z = seq_standardise(d["S"], tr)
        inner_tr, inner_es = folds(y, g, tr)[0]
        seed_rows, P = [], []
        for s_ in LSTM_SEEDS:
            net, ep, es_auc = lstm_train(Z, y, inner_tr, inner_es, seed=s_)
            p_ = lstm_predict(net, Z[va])
            P.append(p_)
            seed_rows.append({"comp": comp, "seed": s_, "best_epoch": ep, "es_auc": es_auc,
                              "val_auc": roc_auc_score(y[va], p_)})
        preds["LSTM"] = np.mean(P, 0)
        sr = pd.DataFrame(seed_rows)
        st["LSTM"] = {**LSTM_CFG, "seeds": LSTM_SEEDS, "final_epochs": int(np.median(sr.best_epoch)),
                      "val_auc_per_seed_mean": float(sr.val_auc.mean()), "val_auc_per_seed_sd": float(sr.val_auc.std())}
        sr.to_csv(E / f"lstm_seeds_val_{comp}.csv", index=False)
        log.append(f"[{comp}] LSTM per-seed val AUC {sr.val_auc.round(3).tolist()} epochs {sr.best_epoch.tolist()}")
        # score
        yv = y[va]
        for k, p_ in preds.items():
            out_tab.append({"comp": comp, "model": k, "name": NAMES[k], **metrics(yv, p_)})
        ci, dd = game_bootstrap(yv, preds, g[va], PAIRS)
        for r in ci.itertuples():
            t = next(t for t in out_tab if t["comp"] == comp and t["model"] == r.model)
            t["auc_lo"], t["auc_hi"] = r.lo, r.hi
        dd["comp"] = comp
        out_d.append(dd)
    tab = pd.DataFrame(out_tab)
    tab.to_csv(E / "val_models.csv", index=False)
    pd.concat(out_d).to_csv(E / "val_deltas.csv", index=False)
    lock = {"locked_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "main_lock_sha256": lock_main["config_sha256"], "bank": BANK, "settings": settings,
            "lgbm_fixed": LGBM_FIXED, "lstm_cfg": LSTM_CFG, "pairs": PAIRS,
            "mr_kernels": MR_KERNELS, "seed": SEED, "lstm_seeds": LSTM_SEEDS,
            "m7_definition": "M2 key poses (PKH, FS) + per-feature mean/sd/min/max/q25/q50/q75 over the 32 frames; "
                             "compared with LR P3 (same key poses + the 32 frames in order)",
            "final_fit": "train+validation; M7/MR C and LGBM params from train-only CV; "
                         "LSTM trained for median early-stopping epoch per seed, 5 seeds averaged",
            "note": "Pre-specified on 2026-12-01 after the LR ladder test had been scored once; "
                    "test results of these models are reported as secondary/exploratory."}
    lock["config_sha256"] = sha256_json({k: v for k, v in lock.items() if k != "locked_at_utc"})
    (E / "lock_extra.json").write_text(json.dumps(lock, indent=1, ensure_ascii=False, default=float))
    txt = "\n".join(log) + "\n\n" + tab.round(3).to_string() + "\n\n" + pd.concat(out_d).round(3).to_string()
    (E / "val_log.md").write_text(txt)
    print(txt)


def run_test():
    T = E / "test"
    if (T / "STARTED").exists():
        sys.exit("extra-model test already started once; refusing to rerun.")
    lock = json.loads((E / "lock_extra.json").read_text())
    h = sha256_json({k: v for k, v in lock.items() if k not in ("locked_at_utc", "config_sha256")})
    assert h == lock["config_sha256"], "lock_extra.json edited after locking"
    lock_main = json.loads((OUT / "lock.json").read_text())
    assert lock_main["config_sha256"] == lock["main_lock_sha256"]
    # code constants must match what was locked
    assert (lock["bank"], lock["mr_kernels"], lock["seed"], lock["lstm_seeds"]) == (BANK, MR_KERNELS, SEED, LSTM_SEEDS)
    assert lock["lgbm_fixed"] == LGBM_FIXED and lock["lstm_cfg"] == LSTM_CFG, "code constants differ from lock"
    T.mkdir(parents=True, exist_ok=True)
    with open(T / "STARTED", "x") as f:  # atomic one-shot guard
        f.write(lock["config_sha256"] + "\n")
    out_tab, out_d, allp = [], [], []
    for comp in COMPS:
        d = load(comp)
        st = lock["settings"][comp]
        y, g = d["y"], d["g"]
        fit, te = d["tr"] | d["va"], d["te"]
        preds = {"LR_P3": lr_pred(comp, d, "P3", lock_main["C"][f"{comp}|P3"], fit, te),
                 "LR_P4": lr_pred(comp, d, "P4", lock_main["C"][f"{comp}|P4"], fit, te)}
        X7 = m7_features(comp, d["S"])
        preds["M7"] = model(st["M7"]["C"]).fit(X7[fit], y[fit]).predict_proba(X7[te])[:, 1]
        X4, _ = matrix(comp, BANK, "P4")
        preds["LGBM"] = LGBMClassifier(**LGBM_FIXED, **st["LGBM"]["params"]).fit(X4[fit], y[fit]).predict_proba(X4[te])[:, 1]
        F = minirocket(d["S"], fit)
        preds["MR"] = model(st["MR"]["C"]).fit(F[fit], y[fit]).predict_proba(F[te])[:, 1]
        Z = seq_standardise(d["S"], fit)
        fit_idx = np.flatnonzero(fit)
        P = [lstm_predict(lstm_train(Z, y, fit_idx, epochs=st["LSTM"]["final_epochs"], seed=s_)[0], Z[te])
             for s_ in st["LSTM"]["seeds"]]
        preds["LSTM"] = np.mean(P, 0)
        lstm_seed_auc = [roc_auc_score(y[te], p) for p in P]
        yt = y[te]
        for k, p_ in preds.items():
            out_tab.append({"comp": comp, "model": k, "name": NAMES[k], **metrics(yt, p_)})
        out_tab[-1]["lstm_seed_auc"] = json.dumps([round(a, 4) for a in lstm_seed_auc])
        ci, dd = game_bootstrap(yt, preds, g[te], lock["pairs"])
        for r in ci.itertuples():
            t = next(t for t in out_tab if t["comp"] == comp and t["model"] == r.model)
            t["auc_lo"], t["auc_hi"] = r.lo, r.hi
        dd["comp"] = comp
        out_d.append(dd)
        pr = d["u"].loc[te, ["video_id", "game_pk", "class_id"]].copy()
        for k, p_ in preds.items():
            pr[f"p_{k}"] = p_
        pr["comp"] = comp
        allp.append(pr)
    tab = pd.DataFrame(out_tab)
    tab.to_csv(T / "test_models.csv", index=False)
    pd.concat(out_d).to_csv(T / "test_deltas.csv", index=False)
    pd.concat(allp).to_csv(T / "predictions_test.csv", index=False)
    (T / "DONE").write_text(lock["config_sha256"] + "\n")
    print(tab.round(3).to_string())
    print(pd.concat(out_d).round(3).to_string())


if __name__ == "__main__":
    {"val": run_val, "test": run_test}[sys.argv[1]]()
