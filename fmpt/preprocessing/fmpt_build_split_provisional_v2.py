"""임시 경기 단위 split v2 (2026-12-07, Cole 용) — fmpt_build_split_provisional.py 복사본, 구종 쌍만 환경변수 FMPT_CLASSES (기본 FF,SL → 원본과 같은 결과) 로 받음.

규칙 (Darvish v2 와 같음)
- 단위 = 경기 (game_pk). bank 포함 투구가 1개 이상인 경기만 배정.
- validation · test 경기 수 = 전체의 15% 씩 (반올림), 시즌별 할당은 바닥값 + 최대 나머지 (동률은 작은 시즌 먼저).
- seed 20261126 로 후보 10,000개 → 시즌별 · split 별 FF/SL bank 투구 수가 기대값에 가깝고, 전체 split FF/SL 수도 기대값에 가까운 후보 선택
  (점수 = Σ (관측 − 기대)² / max(기대, 1), 전체 항은 2배 가중). 모델 점수 · feature · FS · QC 상태는 쓰지 않음.
- Development = train 만.
⚠️ 임시: split 은 split 담당(창민) 역할. 확인 전까지 "provisional" 로 표시.

사용법: python preprocessing/fmpt_build_split_provisional.py <bank_dir> <manifest_ids.csv> <out_dir> <label>
"""
import sys, json, math, random, hashlib, collections
from pathlib import Path
import pandas as pd

bank, manf, out, label = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
SEED, CAND, SPLITS = 20261126, 10000, ("train", "validation", "test")
import os; CL = tuple(os.environ.get("FMPT_CLASSES", "FF,SL").split(","))
out.mkdir(parents=True, exist_ok=True)
el = pd.read_csv(bank / "fmpt_c9_eligibility.csv")
sc = pd.read_csv(bank / "fmpt_c9_scalar.csv", usecols=["video_id"])
m = pd.read_csv(manf, low_memory=False)
m = m[m.pitch.isin(CL)].copy()
m["bank_included"] = m.video_id.isin(set(sc.video_id))
m["fps_class"] = (m.fps.round() >= 45).map({True: "60fps", False: "30fps"})
m["pitch_class"] = m.pitch
games = m.groupby("game_pk").agg(game_date=("date", "first"), season=("season", "first"), fps_class=("fps_class", "first")).reset_index()
for c in CL:
    games[f"{c}_all"] = games.game_pk.map(m[m.pitch_class.eq(c)].groupby("game_pk").size()).fillna(0).astype(int)
    games[f"{c}_bank"] = games.game_pk.map(m[m.pitch_class.eq(c) & m.bank_included].groupby("game_pk").size()).fillna(0).astype(int)
elig = games[sum(games[f"{c}_bank"] for c in CL) > 0].copy()
n = len(elig); hold = round(n * 0.15)
by_s = {s: elig[elig.season == s].sort_values("game_pk") for s in sorted(elig.season.unique())}
base = {s: math.floor(len(g) * hold / n) for s, g in by_s.items()}
rank = sorted(by_s, key=lambda s: (-(len(by_s[s]) * hold / n - base[s]), s))
q = dict(base)
for s in rank[: hold - sum(base.values())]: q[s] += 1
assert sum(q.values()) == hold and all(2 * q[s] < len(g) for s, g in by_s.items()), q
st = {s: {c: int(g[f"{c}_bank"].sum()) for c in CL} for s, g in by_s.items()}
gt = {c: sum(v[c] for v in st.values()) for c in CL}
rng = random.Random(SEED); best, bestA = float("inf"), None
for _ in range(CAND):
    A = {}; score = 0.0; gc = {k: collections.Counter() for k in SPLITS}
    for s, g in by_s.items():
        rows = list(g.itertuples(index=False)); rng.shuffle(rows); k = q[s]
        parts = {"validation": rows[:k], "test": rows[k:2 * k], "train": rows[2 * k:]}
        for sp, part in parts.items():
            for r in part: A[r.game_pk] = sp
            for c in CL:
                obs = sum(getattr(r, f"{c}_bank") for r in part); exp = st[s][c] * len(part) / len(rows)
                score += (obs - exp) ** 2 / max(exp, 1); gc[sp][c] += obs
    for sp in SPLITS:
        share = (n - 2 * hold) / n if sp == "train" else hold / n
        for c in CL:
            exp = gt[c] * share; score += 2 * (gc[sp][c] - exp) ** 2 / max(exp, 1)
    if score < best: best, bestA = score, A
elig["split"] = elig.game_pk.map(bestA)
elig.sort_values(["game_date", "game_pk"]).to_csv(out / "game_assignment_provisional.csv", index=False)
m["split"] = m.game_pk.map(bestA).fillna("unassigned_no_bank_pitch")
cols = ["pitch_uid", "video_id", "play_id", "video_asset_id", "game_pk", "date", "season", "fps_class", "pitch", "pitch_class", "bank_included", "split"]
m[cols].sort_values(["date", "game_pk", "video_id"]).to_csv(out / "split_manifest_provisional.csv", index=False)
elig[elig.split.eq("train")][["game_pk"]].to_csv(out / "development_games.csv", index=False)
sup = m[m.bank_included & m.split.isin(SPLITS)].groupby(["split", "season", "pitch_class"]).size().rename("bank_pitch_count").reset_index()
sup.to_csv(out / "season_pitch_support_provisional.csv", index=False)
summ = {sp: dict(games=int((elig.split == sp).sum()), pitches=int((m.bank_included & m.split.eq(sp)).sum()),
                 classes=m[m.bank_included & m.split.eq(sp)].pitch_class.value_counts().to_dict(),
                 games_by_season={str(k): int(v) for k, v in elig[elig.split == sp].season.value_counts().sort_index().items()}) for sp in SPLITS}
info = dict(label=label, status="PROVISIONAL — split 담당(창민) 확인 전", rule=f"same as Darvish split v2 build_split.py (season quota 15%/15%, {'/'.join(CL)} bank-count balance, seed 20261126, 10,000 candidates)",
            seed=SEED, candidates=CAND, best_score=best, eligible_games=n, holdout_quota_each=hold, holdout_quota_by_season={str(k): v for k, v in q.items()},
            excluded_games_no_bank=int(len(games) - n), bank_dir=str(bank), manifest_sha256=hashlib.sha256(manf.read_bytes()).hexdigest(), summary=summ)
json.dump(info, open(out / "split_summary_provisional.json", "w"), ensure_ascii=False, indent=2)
print(json.dumps(info, ensure_ascii=False, indent=1))
