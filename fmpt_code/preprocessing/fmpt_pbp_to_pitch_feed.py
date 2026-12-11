"""MLB play-by-play JSON (추출 담당이 보존한 source_snapshots/mlb_feed/game_<pk>.json, allPlays 형식) → 투구 단위 표 (2026-11-30, Cueto 용).

출력 열은 Darvish 때 쓴 data/raw/meta_v2/statsapi/darvish_statsapi_pitch_feed.csv 와 같다:
  game_pk, play_id, at_bat_number, pitch_number, inning, half_inning, batter_id, batter_side, pitch_type_statsapi, pitch_desc_statsapi,
  balls_pre, strikes_pre, outs_pre, on_1b_pre, on_2b_pre, on_3b_pre, away_score_pre, home_score_pre
투구 전 상태 계산
- 볼 · 스트라이크: 같은 타석의 바로 앞 투구 뒤 count (첫 투구 0-0).
- 아웃 · 주자 · 점수: 타석 시작 상태 = 같은 하프이닝 앞 타석이 끝난 상태 (하프이닝 첫 타석은 0 아웃 · 주자 없음, 점수는 앞 타석 결과),
  여기에 같은 타석 안에서 이 투구보다 앞선 playIndex 의 주자 이동(도루 · 견제사 · 폭투 등)을 반영.
사용법: python preprocessing/fmpt_pbp_to_pitch_feed.py <mlb_feed_dir> <out.csv> [pitcher_mlbam_id]
"""
import sys, json
from pathlib import Path
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2]); pid = int(sys.argv[3]) if len(sys.argv) > 3 else None
rows = []
BASES = ("1B", "2B", "3B")
for f in sorted(src.glob("game_*.json")):
    gpk = int(f.stem.split("_")[1]); d = json.load(open(f))
    plays = d["allPlays"]
    prev_half, outs0, bases0, score0 = None, 0, set(), (0, 0)
    for p in plays:
        ab = p["about"]; half = (ab["inning"], ab["halfInning"])
        if half != prev_half:
            outs0, bases0 = 0, set()
        prev_half = half
        mv = []
        for r in p.get("runners", []):
            m, det = r.get("movement", {}), r.get("details", {})
            mv.append((det.get("playIndex", 10 ** 6), m.get("start"), m.get("end"), bool(m.get("isOut")), m.get("end") == "score"))
        balls = strikes = 0
        for i, e in enumerate(p.get("playEvents", [])):
            if e.get("isPitch"):
                outs, bases, a, h = outs0, set(bases0), *score0
                for (pi, st, en, isout, scored) in sorted(mv, key=lambda x: x[0]):
                    if pi >= i: continue
                    if st in bases: bases.discard(st)
                    if isout: outs += 1
                    elif en in BASES: bases.add(en)
                    if scored and not isout:
                        if ab["halfInning"] == "top": a += 1
                        else: h += 1
                if pid is None or p["matchup"]["pitcher"]["id"] == pid:
                    rows.append(dict(game_pk=gpk, play_id=e.get("playId"), at_bat_number=ab["atBatIndex"] + 1, pitch_number=e.get("pitchNumber"),
                                     inning=ab["inning"], half_inning=ab["halfInning"], batter_id=p["matchup"]["batter"]["id"],
                                     batter_side=p["matchup"]["batSide"]["code"], pitch_type_statsapi=(e.get("details", {}).get("type") or {}).get("code"),
                                     pitch_desc_statsapi=(e.get("details", {}).get("type") or {}).get("description"),
                                     balls_pre=balls, strikes_pre=strikes, outs_pre=outs, on_1b_pre=int("1B" in bases), on_2b_pre=int("2B" in bases),
                                     on_3b_pre=int("3B" in bases), away_score_pre=a, home_score_pre=h))
                c = e.get("count", {}); balls, strikes = c.get("balls", balls), c.get("strikes", strikes)
        outs0 = p.get("count", {}).get("outs", outs0)
        bases0 = {b for b, k in zip(BASES, ("postOnFirst", "postOnSecond", "postOnThird")) if k in p.get("matchup", {})}
        score0 = (p["result"].get("awayScore", score0[0]), p["result"].get("homeScore", score0[1]))
        if outs0 >= 3: bases0 = set()
F = pd.DataFrame(rows)
F.to_csv(out, index=False)
print(len(F), "pitches,", F.game_pk.nunique(), "games | pitch types", F.pitch_type_statsapi.value_counts().head(8).to_dict())
