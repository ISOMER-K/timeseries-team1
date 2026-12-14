"""Data access for the 6-comparison RQ3 run (plan: reports/multi_v3/PLAN.md, hash-checked).

One interface for every comparison: load(comp) -> Data with masks, labels, groups and
X(rung, norm) for B1 / P1..P4 / P4+B1 / T0 / S0 / H1 / combinations.
The two locked Darvish comparisons reuse darvish_v9 code (same normalised matrices as the locked
results); the four new ones use the same formula implemented here with a per-pitcher pool.
Import this module first in a fresh process per comparison (Darvish FF–SL patches darvish_v9.common).
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[3]
DATA_ROOT = Path(os.environ.get("FMPT_DATA_ROOT", str(REPO / "data"))).expanduser().resolve()
OUT = REPO / "fmpt/modeling/reports/multi_v3"
assert hashlib.sha256((OUT / "PLAN.md").read_bytes()).hexdigest() == (OUT / "PLAN.sha256").read_text().split()[0], \
    "PLAN.md changed after registration"
DV9 = REPO / "fmpt/modeling/darvish_v9"
sys.path.insert(0, str(DV9))
import common as dc  # noqa: E402  (darvish_v9 common: model, tune_C, metrics, game_bootstrap, CTX_COLS)

V9 = DATA_ROOT / "extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final"
V11 = DATA_ROOT / "work/darvish_v11_st_vs_sl/data/delivery/yu_darvish_fmpt_v11_st_vs_sl"
CU = DATA_ROOT / "work/cueto_v3/data/delivery"
FEED = {"darvish": DATA_ROOT / "work/darvish_v11_st_vs_sl/data/raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv",
        "cueto": DATA_ROOT / "work/cueto_v3/data/raw_cueto/meta/cueto_statsapi_pitch_feed.csv"}

SPECS = {  # comp -> pitcher, delivery dir, main subset, classes (0, 1)
    "darvish_ff_st": dict(pitcher="darvish", dir=V9 / "ff_vs_st", sub="include_main", cls=("FF", "SL"), locked="ff_st"),  # v9 label "SL" = sweeper (D-008)
    "darvish_ff_sl": dict(pitcher="darvish", dir=V9 / "ff_vs_sl", sub="include_main_same_season", cls=("FF", "SL"), locked="ff_sl"),
    "darvish_st_sl": dict(pitcher="darvish", dir=V11, sub="include_main_same_season", cls=("ST", "SL")),
    "cueto_ff_sl": dict(pitcher="cueto", dir=CU / "johnny_cueto_fmpt_v3_ff_vs_sl", sub="include_main", cls=("FF", "SL")),
    "cueto_ff_si": dict(pitcher="cueto", dir=CU / "johnny_cueto_fmpt_v3_ff_vs_si", sub="include_main", cls=("FF", "SI")),
    "cueto_sl_si": dict(pitcher="cueto", dir=CU / "johnny_cueto_fmpt_v3_sl_vs_si", sub="include_main", cls=("SL", "SI")),
}
NEW = ["darvish_st_sl", "cueto_ff_sl", "cueto_ff_si", "cueto_sl_si"]
POOL = {"darvish": [V9 / "ff_vs_st", V9 / "ff_vs_sl", V11],
        "cueto": [CU / f"johnny_cueto_fmpt_v3_{c}" for c in ("ff_vs_sl", "ff_vs_si", "sl_vs_si")]}
CTX = dc.CTX_COLS
CNT = ["balls", "strikes"]
H1_CATS = ["FF", "SI", "FC", "SL", "ST", "CU", "OFF", "OTHER", "FIRST"]
H1_MAP = {"FF": "FF", "SI": "SI", "FC": "FC", "SL": "SL", "ST": "ST", "SV": "ST",
          "CU": "CU", "KC": "CU", "CS": "CU", "CH": "OFF", "FS": "OFF"}
BANK_DIR = {"C9": "matrices", "A8": "matrices_A8_pkh_fs"}
RUNG_M = {"P1": "M1", "P2": "M2", "P3": "M4", "P4": "M5"}
K = 5


def _manifest(d: Path, bank: str) -> dict:
    m = d / "contract" / BANK_DIR[bank] / "representation_manifest.json"
    if not m.exists():
        m = d / "contract/representation_manifest.json"
    return json.load(open(m))["columns"]


def _raw(d: Path, bank: str) -> dict:
    cols = _manifest(d, bank)
    return {m: (np.load(d / "contract" / BANK_DIR[bank] / f"X_{m}.npy"), cols[m]) for m in ["M1", "M2", "M4", "M5"]}


def _uid(d: Path, bank: str) -> pd.DataFrame:
    u = pd.read_csv(d / "contract" / BANK_DIR[bank] / "uid_order.csv")
    s = pd.read_csv(d / "features/fmpt_c9_scalar.csv", usecols=["video_id", "season"])
    c = pd.read_csv(d / "features/pitch_context_M0b_full.csv")
    c["inning_top"] = (c.inning_half.astype(str).str.lower() == "top").astype(float)
    c["batter_R"] = (c.batter_side.astype(str).str.upper() == "R").astype(float)
    u = u.merge(s, on="video_id", how="left", validate="one_to_one")
    return u.merge(c[["video_id", "play_id", *CTX]], on="video_id", how="left", validate="one_to_one")


def prev_pitch(pitcher: str, play_ids: pd.Series) -> pd.Series:
    """Previous pitch type in the same at-bat (statsapi order); FIRST for the first pitch."""
    F = pd.read_csv(FEED[pitcher])
    key = F.set_index(["game_pk", "at_bat_number", "pitch_number"]).pitch_type_statsapi
    cur = F.set_index("play_id").loc[play_ids, ["game_pk", "at_bat_number", "pitch_number"]]
    out = []
    for g, a, p in cur.itertuples(index=False):
        out.append("FIRST" if p == 1 else H1_MAP.get(key.get((g, a, p - 1)), "OTHER"))
    return pd.Series(out, index=play_ids.index)


@dataclass
class Data:
    comp: str
    u: pd.DataFrame
    y: np.ndarray
    g: np.ndarray
    tr: np.ndarray
    va: np.ndarray
    te: np.ndarray
    raw: dict            # bank -> {M: (X, cols)}
    means: dict          # bank -> (shrunk game means DataFrame, global Series, M5 cols)
    cache: dict = field(default_factory=dict)

    def X(self, rung: str, norm: bool = True, bank: str = "A8") -> np.ndarray:
        key = (rung, norm, bank)
        if key in self.cache:
            return self.cache[key]
        u = self.u
        if "+" in rung:
            out = np.hstack([self.X(r, norm, bank) for r in rung.split("+")])
        elif rung == "B1":
            out = u[CTX].to_numpy(float)
        elif rung == "B1-cnt":
            out = u[[c for c in CTX if c not in CNT]].to_numpy(float)
        elif rung == "cnt":
            out = u[CNT].to_numpy(float)
        elif rung == "T0":
            X5, c5 = self.raw[bank]["M5"]
            out = X5[:, [c5.index("duration_ms")]]
        elif rung == "S0":
            seasons = sorted(u.season[self.tr].unique())
            out = np.stack([(u.season == s).to_numpy(float) for s in seasons], 1)
        elif rung == "H1":
            out = np.stack([(u.prev_pitch == c).to_numpy(float) for c in H1_CATS], 1)
        else:
            X, cols = self.raw[bank][RUNG_M[rung]]
            out = X
            if norm:
                shr, glob, c5 = self.means[bank]
                idx = [c5.index(c) for c in cols]
                M = shr.reindex(self.g).fillna(glob).to_numpy()[:, idx]
                out = X - M
        self.cache[key] = out
        return out


def _pool_means(pitcher: str, bank: str, train_games: set, override=None):
    """Shrunken per-game mean of M5 over every main pitch of the pitcher (labels unused)."""
    parts, c5 = [], None
    for d in POOL[pitcher]:
        u = _uid(d, bank)
        X5, cols = _raw(d, bank)["M5"]
        c5 = c5 or cols
        assert cols == c5
        m = u.include_main.astype(bool).to_numpy()
        df = pd.DataFrame(X5[m], columns=cols, index=u.video_id.values[m])
        df["game_pk"] = u.game_pk.values[m]
        parts.append(df)
    p = pd.concat(parts)
    dup = p.index.duplicated(keep="first")
    q = p[p.index.duplicated(keep=False)]
    if len(q):  # same pitch in two deliveries must carry the same features
        a = q.groupby(level=0).first()[c5].to_numpy(float)
        b = q.groupby(level=0).last()[c5].to_numpy(float)
        assert np.allclose(a, b, equal_nan=True, atol=1e-6), "pool feature mismatch across deliveries"
    p = p[~dup]
    F = p[c5]
    glob = F[p.game_pk.isin(train_games).to_numpy()].mean()
    s = F.groupby(p.game_pk.values).sum(min_count=1).fillna(0.0)
    n = F.notna().groupby(p.game_pk.values).sum()
    return (s + K * glob) / (n + K), glob, c5


def _darvish_locked(comp: str, bank: str):
    """uid table + normalised-matrix means exactly as in the locked Darvish final run."""
    key = SPECS[comp]["locked"]
    if key == "ff_sl" and not getattr(dc, "_multi_patched", False):
        newmap = pd.read_csv(dc.OUT / "ff_sl_resplit/game_assignment.csv").set_index("game_pk").split_new.to_dict()
        orig = dc.uid_table

        def uid_new(c, b="C9"):
            u = orig(c, b)
            u["split"] = [newmap.get(g, s) for g, s in zip(u.game_pk, u.split)]
            return u
        dc.uid_table = uid_new
        dc._multi_patched = True
    import run_game_norm as rgn  # noqa: E402  (imports dc.uid_table after the patch)
    if key == "ff_sl":
        rgn.uid_table = dc.uid_table  # module may be cached from an earlier FF–ST load in this process
    else:
        assert not getattr(dc, "_multi_patched", False), "load darvish_ff_st before darvish_ff_sl in one process"
    assert rgn.uid_table is dc.uid_table
    rgn.BANK = bank
    shr, glob, c5 = rgn.game_means("all")
    u = dc.uid_table(key, bank)
    return u, (shr, glob, c5), rgn


def load(comp: str, banks=("A8", "C9")) -> Data:
    sp = SPECS[comp]
    raws, means = {}, {}
    if "locked" in sp:
        u = None
        for b in banks:
            ub, means[b], rgn = _darvish_locked(comp, b)
            if u is None:
                u = ub
            assert (ub.video_id.values == u.video_id.values).all(), "A8/C9 row order differs"
            raws[b] = {m: (np.load(sp["dir"] / "contract" / BANK_DIR[b] / f"X_{m}.npy"), _manifest(sp["dir"], b)[m])
                       for m in ["M1", "M2", "M4", "M5"]}
        ctx = _uid(sp["dir"], banks[0])[["video_id", "play_id"]]
        u = u.merge(ctx, on="video_id", how="left", validate="one_to_one")
    else:
        u = _uid(sp["dir"], banks[0])
        trg = set(u.game_pk[u.split == "train"])
        for b in banks:
            assert (_uid(sp["dir"], b).video_id.values == u.video_id.values).all()
            raws[b] = _raw(sp["dir"], b)
            means[b] = _pool_means(sp["pitcher"], b, trg)
    assert (u.pitch_class.isin(sp["cls"])).all() and set(u.class_id) == {0, 1}
    assert (u[u.class_id == 0].pitch_class == sp["cls"][0]).all()
    u["prev_pitch"] = prev_pitch(sp["pitcher"], u.play_id).values
    m = u[sp["sub"]].astype(bool).to_numpy()
    return Data(comp=comp, u=u, y=u.class_id.to_numpy(), g=u.game_pk.to_numpy(),
                tr=m & (u.split == "train").to_numpy(), va=m & (u.split == "validation").to_numpy(),
                te=m & (u.split == "test").to_numpy(), raw=raws, means=means)


if __name__ == "__main__":  # self-check: shapes, masks, and Darvish locked normalisation reproduced
    for c in sys.argv[1:] or list(SPECS):
        d = load(c)
        n = {k: int(v.sum()) for k, v in (("tr", d.tr), ("va", d.va), ("te", d.te))}
        pos = {k: int(d.y[v].sum()) for k, v in (("tr", d.tr), ("va", d.va), ("te", d.te))}
        print(c, n, "class1", pos, "P4", d.X("P4").shape, "H1 first share %.2f" % (d.u.prev_pitch[d.tr] == "FIRST").mean())
        assert not np.isnan(d.X("T0")[d.tr | d.va | d.te]).all()
