"""
FMPT: 분할 담당이 준 경기 split 을 우리 투구 목록과 맞춰 보는 점검 (역할 분담 "경기 분할 기준 일치 여부 확인", 2026-11-25)

입력
  --split  분할 담당의 CSV: game_pk (또는 game_id) 열 + split 열 (값 예: train / val / test, development / test)
  --list   우리 투구 목록 (기본 data/delivery/<run>/pitch_list.csv)
  --dev    Development 로 볼 split 값들 (기본 "train,val,development,dev")
점검
  1. 한 경기가 두 split 에 들어갔는지 (있으면 중단)
  2. 우리 목록의 경기가 split 에 다 있는지 / split 에만 있는 경기
  3. 투구 단위로 같은 경기 투구가 같은 split 인지 (경기 단위 분할)
  4. split × class (× 시즌) 수량 — 구성 비율 확인용 (QC · 수량만, 성능 아님)
출력 (--out, 기본 data/split_check/)
  split_check_report.txt, split_counts.csv, development_games.csv (fmpt_fs_rule.py --train, s4 range_fit_games_file 에 사용)
사용법: python preprocessing/fmpt_split_check.py --split <split.csv> [--list ...] [--dev train,val] [--out DIR]
"""
import argparse, sys
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", required=True)
    ap.add_argument("--list", default=str(ROOT / "data" / "delivery" / "yu_darvish_fmpt_v2" / "pitch_list.csv"))
    ap.add_argument("--dev", default="train,val,development,dev")
    ap.add_argument("--out", default=str(ROOT / "data" / "split_check"))
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    log = []; say = lambda *x: (print(*x), log.append(" ".join(str(y) for y in x)))
    sp = pd.read_csv(a.split); L = pd.read_csv(a.list, low_memory=False)
    key = "game_pk" if "game_pk" in sp and "game_pk" in L else "game_id"
    scol = next((c for c in ["split", "fold", "set", "partition"] if c in sp), None)
    if scol is None:
        sys.exit(f"[중단] split 열을 못 찾음: {list(sp.columns)}")
    sp[key] = sp[key].astype(str); L[key] = L[key].astype(str)
    g = sp.groupby(key)[scol].nunique()
    multi = g[g > 1]
    say(f"[1] 경기 {len(g)}개 | 두 split 이상에 들어간 경기 {len(multi)}개" + (f": {list(multi.index[:10])}" if len(multi) else ""))
    if len(multi):
        (out / "split_check_report.txt").write_text("\n".join(log), encoding="utf-8"); sys.exit("[중단] 경기 단위 분할이 아님")
    gm = sp.drop_duplicates(key).set_index(key)[scol]
    ours = set(L[key]); theirs = set(gm.index)
    say(f"[2] 우리 목록 경기 {len(ours)} | split 에 없음 {len(ours - theirs)} | split 에만 있음 {len(theirs - ours)}")
    if ours - theirs:
        say("    split 에 없는 경기: " + ", ".join(sorted(ours - theirs)[:20]))
    L["split"] = L[key].map(gm)
    say(f"[3] 투구 {len(L)} | split 배정됨 {int(L.split.notna().sum())} | 경기 단위 일관성: 같은 경기 투구는 모두 같은 split (경기 → split 1:1 확인됨)")
    inc = next((c for c in ["include_main_provisional", "bank_included"] if c in L), None)
    grp = [c for c in ["split", "pitch_class"] if c in L]
    C = L.groupby(grp).agg(pitches=("video_id", "size"), games=(key, "nunique"),
                           **({f"{inc}": (inc, "sum")} if inc else {})).reset_index()
    if "season" in L:
        S = L.pivot_table(index="season", columns=["split", "pitch_class"], values="video_id", aggfunc="count", fill_value=0)
        say("[4b] 시즌 × split × class (투구 수)\n" + S.to_string())
    C.to_csv(out / "split_counts.csv", index=False)
    say("[4] split × class\n" + C.to_string(index=False))
    if "pitch_class" in L and inc:
        r = L[L[inc].astype(bool)].groupby("split").pitch_class.apply(lambda s: (s == "SL").mean()).round(3)
        say("[4c] split 별 SL 비율 (" + inc + ")\n" + r.to_string())
    devs = [v.strip() for v in a.dev.split(",")]
    dev = gm[gm.astype(str).isin(devs)]
    pd.DataFrame({key: dev.index}).to_csv(out / "development_games.csv", index=False)
    say(f"[5] Development 경기 {len(dev)}개 ({sorted(set(dev.astype(str)))}) → {out / 'development_games.csv'}")
    (out / "split_check_report.txt").write_text("\n".join(log) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
