"""
FMPT 1단계: FF/SI 수량과 투구–경기–구종 연결 점검.

기존 v2 파이프라인 결과(s1_selection.csv, s4_events.csv)를 읽기만 하고, 새 결과는 data/cohort/ 에 쓴다.
기존 FML 결과 폴더는 건드리지 않는다.

단계 정의 (구종별로 센다)
  raw         manifest 전체 클립
  s1_keep     단계 1 품질 통과 (카메라 구도, 파일, 하체 잘림, 동작 없음 등)
  s4_detect   단계 4 이벤트 검출 성공
  pkh_fs_ok   PKH·FS 둘 다 있고 PKH→FS 길이가 정상 범위 (ok_pkh_fs)
  fs_plaus    위 + d_fs_br_ms <= 250 (FS 조기 검출 의심 제외, 임시 기준. BR* 는 품질 판정에만 쓰고 입력에는 안 쓴다)
  normalized  단계 3 정규화 결과가 있음 (step3_target: PKH→BR* 정상까지 요구)
각 단계는 30fps/60fps 를 나눠서도 센다.

사용법: python preprocessing/fmpt_cohort_audit.py
"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "cohort"
RUNS = {  # 투수: 기존 v2 결과 폴더 (없으면 건너뜀)
    "Darvish": Path("/home/claude/darvish/data/runs/yu_darvish_v2"),
    "Ohtani": Path("/home/claude/ohtani/data/runs/shohei_ohtani_v2"),
    "Cole": Path("/home/claude/cole/data/runs/gerrit_cole_v2"),
}
TYPES = ["FF", "SI"]
FS_BR_MAX_MS = 250
STAGES = ["raw", "s1_keep", "s4_detect", "pkh_fs_ok", "fs_plaus", "normalized"]


def load(run):
    s = pd.read_csv(run / "s1_selection.csv", low_memory=False)
    e = pd.read_csv(run / "s4_events.csv")
    ecols = ["video_id", "fail", "pkh_idx", "fs_idx", "fs_method", "d_pkh_fs_ms", "d_fs_br_ms", "ok_pkh_fs", "step3_target"]
    d = s.merge(e[ecols], on="video_id", how="left", validate="one_to_one").copy()
    d["fps_class"] = d.fps_native.map(lambda f: "60fps" if f > 45 else ("30fps" if f > 0 else "unknown"))
    d["raw"] = True
    d["s1_keep"] = d.keep.astype(bool)
    d["s4_detect"] = d.s1_keep & d.pkh_idx.notna() & d.fail.fillna("").astype(str).str.strip().eq("")
    d["pkh_fs_ok"] = d.s4_detect & d.fs_idx.notna() & d.ok_pkh_fs.fillna(False).astype(bool)
    d["fs_early"] = d.pkh_fs_ok & (d.d_fs_br_ms > FS_BR_MAX_MS)
    d["fs_plaus"] = d.pkh_fs_ok & ~d.fs_early & d.d_fs_br_ms.notna()
    d["normalized"] = d.s4_detect & d.step3_target.fillna(False).astype(bool)
    return d


def link_audit(name, d):
    rows = []
    def add(check, n, note=""):
        rows.append({"pitcher": name, "check": check, "n": int(n), "note": note})
    add("clips", len(d))
    for c in ["video_id", "pitch_uid", "play_id"]:
        add(f"duplicate_{c}", d[c].duplicated(keep=False).sum() if c in d else -1)
    add("duplicate_raw_file", d.raw_sha256.dropna().loc[lambda x: x != ""].duplicated(keep=False).sum(), "같은 keypoint 파일을 두 투구가 공유")
    for c in ["game_id", "date", "pitch_type", "play_id"]:
        add(f"missing_{c}", d[c].isna().sum())
    for c in ["game_pk", "at_bat_number", "pitch_number"]:
        add(f"missing_{c}", d[c].isna().sum(), "실제 경기 ID·타석·투구 번호")
    add("pitch_type_changed_vs_manifest", (d.pitch_type != d.pitch_manifest).sum() if "pitch_manifest" in d else -1,
        "candidate_manifest pitch_type_normalized 와 manifest 값이 다름")
    add("pitch_type_not_FF_SI", (~d.pitch_type.isin(TYPES)).sum())
    add("fps_unknown", (d.fps_class == "unknown").sum(), "keypoint 파일 없음")
    add("date_vs_season_mismatch", (pd.to_datetime(d.date).dt.year != d.season).sum())
    add("multiple_pitchers", d.pitcher_id.nunique() - 1)
    per_date = d.groupby("date").size()
    add("max_clips_per_date", per_date.max(), "더블헤더 의심 기준 참고 (date proxy)")
    fps_mix = d.groupby("game_id").fps_class.nunique()
    add("games_with_mixed_fps", (fps_mix > 1).sum(), "한 경기 안에 30fps·60fps 가 섞임")
    return rows


def counts(name, d):
    rows = []
    for fps in ["all", "60fps", "30fps"]:
        x = d if fps == "all" else d[d.fps_class == fps]
        for st in STAGES:
            y = x[x[st]]
            r = {"pitcher": name, "fps": fps, "stage": st}
            for t in TYPES:
                yt = y[y.pitch_type == t]
                r[f"{t}_pitches"] = len(yt); r[f"{t}_games"] = yt.game_id.nunique()
            g = y.groupby("game_id").pitch_type.agg(lambda s: set(s) >= set(TYPES))
            both = g[g].index
            r["games_both"] = len(both)
            yb = y[y.game_id.isin(both)]
            r["FF_in_both_games"] = int((yb.pitch_type == "FF").sum()); r["SI_in_both_games"] = int((yb.pitch_type == "SI").sum())
            rows.append(r)
    return rows


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    cnt, aud, early, lines = [], [], [], []
    for name, run in RUNS.items():
        if not (run / "s1_selection.csv").exists():
            lines.append(f"[{name}] 결과 폴더 없음, 건너뜀: {run}"); continue
        d = load(run)
        cnt += counts(name, d); aud += link_audit(name, d)
        # FS 조기 검출 비율 (구종 × fps)
        x = d[d.pkh_fs_ok]
        for (t, f), g in x.groupby(["pitch_type", "fps_class"]):
            early.append({"pitcher": name, "pitch_type": t, "fps": f, "n_pkh_fs_ok": len(g),
                          "fs_early": int(g.fs_early.sum()), "fs_early_rate": round(g.fs_early.mean(), 3),
                          "fs_method_ankle_speed_rate": round((g.fs_method == "ankle_speed").mean(), 3),
                          "median_d_pkh_fs_ms": g.d_pkh_fs_ms.median()})
        # 투구별 연결표 (다른 담당과 공유할 목록)
        keep = ["video_id", "pitch_uid", "play_id", "pitcher_id", "game_id", "group_source", "game_pk", "date", "season",
                "pitch_type", "fps_native", "fps_class", "s1_keep", "exclude_reasons", "s4_detect", "fail", "fs_method",
                "d_pkh_fs_ms", "d_fs_br_ms", "pkh_fs_ok", "fs_early", "fs_plaus", "normalized"]
        d[keep].to_csv(OUT / f"pitch_link_{name.lower()}.csv", index=False)
        lines.append(f"[{name}] {len(d)} 클립 → pitch_link_{name.lower()}.csv")
    pd.DataFrame(cnt).to_csv(OUT / "cohort_counts.csv", index=False)
    pd.DataFrame(aud).to_csv(OUT / "link_audit.csv", index=False)
    pd.DataFrame(early).to_csv(OUT / "fs_early_by_type.csv", index=False)
    (OUT / "audit_log.txt").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
