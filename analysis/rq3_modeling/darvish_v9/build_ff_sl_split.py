"""FF–SL re-split (post-hoc, rule fixed in reports/darvish_v9/ff_sl_resplit/PLAN.md before generation).

Same algorithm as split v2 (data/split/Yu_Darvish_FF_ST_game_stratified_v2/build_split.py):
game-level, 15 % validation + 15 % test games with season quotas by largest remainder,
10,000 seeded candidates, score = season×split FF/SL deviation + 2 × global split deviation.
Input: FF–SL analysis set include_main_same_season (2019–23). Labels used only to balance counts.

Run: ts_env/bin/python -I analysis/rq3_modeling/darvish_v9/build_ff_sl_split.py
"""
import collections
import hashlib
import json
import math
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import OUT, sha256_file, uid_table  # noqa: E402

D = OUT / "ff_sl_resplit"
assert hashlib.sha256((D / "PLAN.md").read_bytes()).hexdigest() == (D / "PLAN.sha256").read_text().split()[0]
SEED, CANDIDATES, SPLITS = 20261201, 10_000, ("train", "validation", "test")

u = uid_table("ff_sl", "A8")
x = u[u.include_main_same_season == 1].copy()
assert not (x.split == "excluded_prior_test").any()
x["cls"] = x.pitch_class.map({"FF": "FF", "SL": "SL"})
gc = x.groupby(["game_pk", "cls"]).size().unstack(fill_value=0).reindex(columns=["FF", "SL"], fill_value=0)
gs = x.groupby("game_pk").season.first().astype(int)
games = pd.DataFrame({"season": gs, "FF": gc.FF, "SL": gc.SL}).reset_index()
by_season = {s: sorted(g.game_pk.tolist()) for s, g in games.groupby("season")}
cnt = games.set_index("game_pk")[["FF", "SL"]].to_dict("index")

n = len(games)
target = round(n * 0.15)
base = {s: math.floor(len(g) * target / n) for s, g in by_season.items()}
rank = sorted(by_season, key=lambda s: (-(len(by_season[s]) * target / n - base[s]), s))
quotas = dict(base)
for s in rank[:target - sum(base.values())]:
    quotas[s] += 1
assert sum(quotas.values()) == target and all(2 * quotas[s] < len(g) for s, g in by_season.items())

season_tot = {s: {c: sum(cnt[g][c] for g in gl) for c in ("FF", "SL")} for s, gl in by_season.items()}
glob_tot = {c: sum(v[c] for v in season_tot.values()) for c in ("FF", "SL")}
rng = random.Random(SEED)
best, best_assign = float("inf"), None
for _ in range(CANDIDATES):
    assign, score = {}, 0.0
    gcount = {sp: collections.Counter() for sp in SPLITS}
    for s, gl in by_season.items():
        sh = gl.copy()
        rng.shuffle(sh)
        q = quotas[s]
        parts = {"validation": sh[:q], "test": sh[q:2 * q], "train": sh[2 * q:]}
        for sp, part in parts.items():
            for g in part:
                assign[g] = sp
            for c in ("FF", "SL"):
                obs = sum(cnt[g][c] for g in part)
                exp = season_tot[s][c] * len(part) / len(gl)
                score += (obs - exp) ** 2 / max(exp, 1)
                gcount[sp][c] += obs
    for sp in SPLITS:
        share = (n - 2 * target) / n if sp == "train" else target / n
        for c in ("FF", "SL"):
            exp = glob_tot[c] * share
            score += 2 * (gcount[sp][c] - exp) ** 2 / max(exp, 1)
    if score < best:
        best, best_assign = score, assign

games["split_new"] = games.game_pk.map(best_assign)
games["split_v2"] = games.game_pk.map(x.groupby("game_pk").split.first())
games.sort_values(["season", "game_pk"]).to_csv(D / "game_assignment.csv", index=False)
pm = x[["video_id", "pitch_uid", "game_pk", "season", "pitch_class", "split"]].rename(columns={"split": "split_v2"})
pm["split_new"] = pm.game_pk.map(best_assign)
pm.to_csv(D / "pitch_manifest.csv", index=False)

tab = pm.groupby(["season", "pitch_class", "split_new"]).size().unstack("split_new").reindex(columns=list(SPLITS)).fillna(0).astype(int)
tab.to_csv(D / "season_class_counts_new.csv")
tab_old = pm.groupby(["season", "pitch_class", "split_v2"]).size().unstack("split_v2").reindex(columns=list(SPLITS)).fillna(0).astype(int)
tab_old.to_csv(D / "season_class_counts_v2.csv")
summary = {
    "plan_sha256": (D / "PLAN.sha256").read_text().split()[0], "seed": SEED, "candidates": CANDIDATES,
    "best_score": best, "eligible_games": n, "holdout_games_each": target, "quotas_by_season": {str(k): v for k, v in quotas.items()},
    "uid_order_sha256": sha256_file(Path(__file__).resolve().parents[3] / "data/extracted/darvish_v9/data/delivery/yu_darvish_fmpt_v9_final/ff_vs_sl/contract/matrices_A8_pkh_fs/uid_order.csv"),
    "by_split": {sp: {"games": int((games.split_new == sp).sum()),
                      "FF": int(pm[(pm.split_new == sp) & (pm.pitch_class == "FF")].shape[0]),
                      "SL": int(pm[(pm.split_new == sp) & (pm.pitch_class == "SL")].shape[0]),
                      "games_both_classes": int(((games.split_new == sp) & (games.FF > 0) & (games.SL > 0)).sum())}
                 for sp in SPLITS},
    "games_moved_from_v2": int((games.split_new != games.split_v2).sum()),
}
(D / "split_summary.json").write_text(json.dumps(summary, indent=1, ensure_ascii=False))
print(json.dumps(summary, indent=1, ensure_ascii=False))
fmt = lambda t: t.apply(lambda r: f"{r.train} / {r.validation} / {r.test}", axis=1).unstack("pitch_class")  # noqa: E731
print("NEW\n", fmt(tab).to_string(), "\nV2\n", fmt(tab_old).to_string())
