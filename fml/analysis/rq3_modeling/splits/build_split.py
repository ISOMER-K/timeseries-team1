"""Game-level split stratified by season × all compared pitch types.

Rule fixed in reports/splits/SPLIT_CRITERIA.md (hash checked). Same algorithm as
darvish_v9/build_ff_sl_split.py, generalised to k classes and read straight from the
delivery pitch table.

Run: ts_env/bin/python -I analysis/rq3_modeling/splits/build_split.py {cueto_v2_ff_sl_si|darvish_v10_st_sl}
"""
import collections
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parents[3]
EXT = REPO / "data/extracted"
OUT = REPO / "analysis/rq3_modeling/reports/splits"
assert hashlib.sha256((OUT / "SPLIT_CRITERIA.md").read_bytes()).hexdigest() == (OUT / "SPLIT_CRITERIA.sha256").read_text().split()[0]

CONFIGS = {
    "cueto_v2_ff_sl_si": dict(
        table=EXT / "cueto_v1/johnny_cueto/fmpt_cueto_v2/data/delivery/johnny_cueto_fmpt_v2/pitch_table_all.csv",
        masks=["include_main_ff_vs_sl", "include_main_ff_vs_si", "include_main_sl_vs_si"],
        classes=["FF", "SL", "SI"], seasons=None, seed=20261207),
    "darvish_v10_st_sl": dict(
        table=EXT / "darvish_v9_stsl/다르빗슈/fmpt_darvish_v10_st_vs_sl/data/delivery/yu_darvish_fmpt_v10_st_vs_sl/pitch_table.csv",
        masks=["include_main_same_season"],
        classes=["ST", "SL"], seasons=range(2019, 2024), seed=20261208),
}
CANDIDATES, SPLITS = 10_000, ("train", "validation", "test")


def build(name: str) -> dict:
    cfg = CONFIGS[name]
    d = OUT / name
    d.mkdir(exist_ok=True)
    t = pd.read_csv(cfg["table"])
    x = t[t[cfg["masks"]].fillna(0).max(axis=1) == 1].copy()
    x = x[x.split != "excluded_prior_test"]
    if cfg["seasons"] is not None:
        x = x[x.season.isin(cfg["seasons"])]
    x["cls"] = x.pitch_type_raw
    C = cfg["classes"]
    assert set(x.cls) <= set(C), set(x.cls)

    gc = x.groupby(["game_pk", "cls"]).size().unstack(fill_value=0).reindex(columns=C, fill_value=0)
    games = gc.join(x.groupby("game_pk").season.first().astype(int)).reset_index()
    by_season = {s: sorted(g.game_pk.tolist()) for s, g in games.groupby("season")}
    cnt = games.set_index("game_pk")[C].to_dict("index")

    n = len(games)
    target = round(n * 0.15)
    base = {s: math.floor(len(g) * target / n) for s, g in by_season.items()}
    rank = sorted(by_season, key=lambda s: (-(len(by_season[s]) * target / n - base[s]), s))
    quotas = dict(base)
    for s in rank[:target - sum(base.values())]:
        quotas[s] += 1
    assert sum(quotas.values()) == target and all(2 * quotas[s] < len(g) for s, g in by_season.items())

    season_tot = {s: {c: sum(cnt[g][c] for g in gl) for c in C} for s, gl in by_season.items()}
    glob_tot = {c: sum(v[c] for v in season_tot.values()) for c in C}
    rng = random.Random(cfg["seed"])
    best, best_assign = float("inf"), None
    for _ in range(CANDIDATES):
        assign, score = {}, 0.0
        gcount = {sp: collections.Counter() for sp in SPLITS}
        for s, gl in by_season.items():
            sh = gl.copy()
            rng.shuffle(sh)
            q = quotas[s]
            for sp, part in {"validation": sh[:q], "test": sh[q:2 * q], "train": sh[2 * q:]}.items():
                for g in part:
                    assign[g] = sp
                for c in C:
                    obs = sum(cnt[g][c] for g in part)
                    exp = season_tot[s][c] * len(part) / len(gl)
                    score += (obs - exp) ** 2 / max(exp, 1)
                    gcount[sp][c] += obs
        for sp in SPLITS:
            share = (n - 2 * target) / n if sp == "train" else target / n
            for c in C:
                exp = glob_tot[c] * share
                score += 2 * (gcount[sp][c] - exp) ** 2 / max(exp, 1)
        if score < best:
            best, best_assign = score, assign

    games["split_new"] = games.game_pk.map(best_assign)
    games["split_old"] = games.game_pk.map(x.groupby("game_pk").split.first())
    games.sort_values(["season", "game_pk"]).to_csv(d / "game_assignment.csv", index=False)
    pm = x[["video_id", "pitch_uid", "game_pk", "season", "cls", "split", *cfg["masks"]]].rename(
        columns={"split": "split_old", "cls": "pitch_class"})
    pm["split_new"] = pm.game_pk.map(best_assign)
    assert pm.split_new.notna().all()
    pm.to_csv(d / "pitch_manifest.csv", index=False)
    for col in ("split_new", "split_old"):
        tab = pm.groupby(["season", "pitch_class", col]).size().unstack(col).reindex(columns=list(SPLITS)).fillna(0).astype(int)
        tab.to_csv(d / f"season_class_counts_{col.split('_')[1]}.csv")

    def per_split(col: str, mask: str | None = None) -> dict:
        m = pm if mask is None else pm[pm[mask] == 1]
        return {sp: {c: int(((m[col] == sp) & (m.pitch_class == c)).sum()) for c in C} for sp in SPLITS}

    summary = {
        "name": name, "criteria_sha256": (OUT / "SPLIT_CRITERIA.sha256").read_text().split()[0],
        "input_table": str(cfg["table"].relative_to(REPO)), "input_sha256": hashlib.sha256(cfg["table"].read_bytes()).hexdigest(),
        "masks": cfg["masks"], "classes": C, "seed": cfg["seed"], "candidates": CANDIDATES, "best_score": best,
        "eligible_games": n, "holdout_games_each": target, "quotas_by_season": {str(k): v for k, v in quotas.items()},
        "games_by_split": {sp: int((games.split_new == sp).sum()) for sp in SPLITS},
        "games_moved_from_old": int((games.split_new != games.split_old).sum()),
        "pitches_new": {m: per_split("split_new", m) for m in cfg["masks"]},
        "pitches_old": {m: per_split("split_old", m) for m in cfg["masks"]},
    }
    (d / "split_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
    return summary


def season_share_gap(name: str, col: str) -> float:
    """Largest |train share − test share| of any class within any season (the 2019-SL failure metric)."""
    tab = pd.read_csv(OUT / name / f"season_class_counts_{col}.csv")
    tab["tot"] = tab[list(SPLITS)].sum(axis=1)
    sh = tab.assign(tr=tab.train / tab.groupby("season").train.transform("sum"),
                    te=tab.test / tab.groupby("season").test.transform("sum").replace(0, float("nan")))
    return float((sh.tr - sh.te).abs().max())


if __name__ == "__main__":
    for nm in sys.argv[1:] or CONFIGS:
        s = build(nm)
        print(json.dumps({k: s[k] for k in ("name", "eligible_games", "games_by_split", "games_moved_from_old", "pitches_new", "pitches_old")}, ensure_ascii=False))
        print(f"  max season class-share gap train vs test: new {season_share_gap(nm, 'new'):.2f} · old {season_share_gap(nm, 'old'):.2f}")
