"""
입력 준비 (v2 형식 데이터셋용): v2 manifest(132열)에 candidate_manifest 의 식별 정보를 붙이고, label·context 표를 따로 만든다.

prepare_inputs.py (Gerrit Cole 용) 와의 차이
  - Gerrit Cole 은 keypoint 가 v1 추출본이라 v1 manifest + v2 식별 열을 합쳤다 (docs/decisions/D05).
  - v2 형식 데이터셋(예: Shohei Ohtani)은 keypoint·manifest 가 처음부터 v2 하나뿐이다.
    대신 raw/manifest.csv 의 game_pk·at_bat_number·pitch_number 가 비어 있어 candidate_manifest 에서 가져온다.
  - raw/manifest.csv 의 keypoint_file 은 추출한 컴퓨터의 절대 경로라, 파일 이름만 남겨 raw_dir 기준 keypoints/<파일>로 바꾼다.

입력 (data/raw/ 기준)
  manifest.csv                 v2 manifest (132열)
  keypoints/*.npz              keypoint 파일
  meta_v2/candidate_manifest.csv   식별 정보·label·context (데이터셋 metadata/ 폴더에서 복사)
출력
  data/raw/manifest_ids.csv        파이프라인 입력 (manifest + 식별 열 + raw 파일 sha256)
  data/labels/labels_context.csv   투구별 label·context 표 (pose feature 에 넣지 말 것)
  data/labels/label_audit_by_game.csv, label_audit.txt
사용법: python preprocessing/prepare_inputs_v2.py [raw_version 설명]
"""
import json, sys
import numpy as np, pandas as pd
from pathlib import PureWindowsPath, PurePosixPath
from config import ROOT
from prepare_inputs import SAVANT_TO_ID, CENTER, OUT_DIR, sha256

RAW = ROOT / "data" / "raw"; META = RAW / "meta_v2"; LAB = ROOT / "data" / "labels"
ID_COLS = ["game_pk", "pitcher_mlbam_id", "at_bat_number", "pitch_number"]


def basename(p):
    if not isinstance(p, str) or not p:
        return None
    return (PureWindowsPath(p) if "\\" in p else PurePosixPath(p)).name


def main(raw_version):
    LAB.mkdir(parents=True, exist_ok=True)
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    m = pd.read_csv(RAW / "manifest.csv", low_memory=False)
    cm = pd.read_csv(META / "candidate_manifest.csv", low_memory=False)
    if set(cm.video_id) != set(m.video_id):
        raise ValueError("candidate_manifest 의 video_id 집합이 manifest 와 다르다")
    if m.pitch_uid.duplicated().any():
        raise ValueError("pitch_uid 중복: 한 투구에 영상이 여러 개 → 집계 단위 처리를 다시 설계해야 함")

    # ------------------------------------------------ 식별 열: manifest 에 비어 있으면 candidate 값으로
    filled = []
    for c in ID_COLS:
        if c in m.columns and m[c].notna().any():
            continue
        m = m.drop(columns=[c], errors="ignore").merge(cm[["video_id", c]], on="video_id", how="left", validate="one_to_one")
        filled.append(c)
    say(f"candidate_manifest 에서 가져온 식별 열: {filled}")
    m = m.merge(cm[["video_id", "pitch_type_normalized"]], on="video_id", how="left", validate="one_to_one")
    m["pitch_manifest"] = m["pitch"]
    m["pitch"] = m["pitch_type_normalized"]
    fixed = m[m.pitch != m.pitch_manifest]
    say(f"구종 수정 {len(fixed)}개" + (": " + ", ".join(f"{r.video_id} {r.pitch_manifest}→{r.pitch}" for r in fixed.itertuples()) if len(fixed) else ""))
    m = m.drop(columns=["pitch_type_normalized"])
    # 경기 ID: game_pk 가 있으면 game_pk, 전부 비어 있으면 날짜를 경기 단위로 쓴다 (한 투수가 한 날짜에 한 경기만 등판한다는 가정)
    if m.game_pk.notna().all():
        m["game_pk"] = m.game_pk.astype("int64"); m["game_id"] = m.game_pk.astype(str); m["group_source"] = "game_pk"
        g_per_date = m.groupby("date").game_pk.nunique().max(); d_per_game = m.groupby("game_pk").date.nunique().max()
        say(f"game_pk {m.game_pk.nunique()}개, 날짜 {m.date.nunique()}개, 날짜당 최대 game {g_per_date}, game 당 최대 날짜 {d_per_game}")
    elif m.game_pk.isna().all():
        m["game_id"] = "date_" + m.date.astype(str); m["group_source"] = "date_proxy"
        say(f"game_pk 가 모든 행에서 비어 있음 → 날짜를 경기 단위로 사용 (group_source = date_proxy): {m.game_id.nunique()}개 날짜")
    else:
        raise ValueError(f"game_pk 가 일부 행만 비어 있다 ({int(m.game_pk.isna().sum())}개): 섞어 쓰지 않도록 원인 확인 필요")

    # ------------------------------------------------ keypoint 경로: 추출 컴퓨터의 절대 경로 → raw_dir 기준 상대 경로
    m["keypoint_file_source"] = m["keypoint_file"]
    m["keypoint_file"] = [f"keypoints/{b}" if b else np.nan for b in m.keypoint_file.map(basename)]
    exists = m.keypoint_file.map(lambda f: isinstance(f, str) and (RAW / f).exists())
    say(f"keypoint 파일 있음 {int(exists.sum())} / {len(m)} (경로 없음 {int(m.keypoint_file.isna().sum())}, "
        f"경로는 있으나 파일 없음 {int((m.keypoint_file.notna() & ~exists).sum())})")
    m.loc[~exists, "keypoint_file"] = np.nan
    m["raw_sha256"] = [sha256(RAW / f) if isinstance(f, str) else "" for f in m.keypoint_file]
    m["raw_version"] = raw_version
    front = ["video_id", "pitch_uid", "video_asset_id", "play_id", "game_id", "game_pk", "group_source", "pitcher", "pitcher_mlbam_id",
             "pitch", "pitch_manifest", "date", "season", "at_bat_number", "pitch_number", "keypoint_file", "raw_sha256", "raw_version"]
    m = m[front + [c for c in m.columns if c not in front]]
    m.to_csv(RAW / "manifest_ids.csv", index=False)

    # ------------------------------------------------ labels_context.csv (prepare_inputs.py 와 같은 정의)
    c = cm.copy()
    zone_ok = c.zone_source_raw.notna()
    c["zone_source_raw"] = c.zone_source_raw.astype("Int64")
    bad = set(c.zone_source_raw.dropna().astype(int)) - set(SAVANT_TO_ID)
    if bad:
        raise ValueError(f"예상하지 못한 zone 번호: {bad}")
    c["zone_scheme"] = "savant_1-9_11-14_catcher_view"
    c["zone_id"] = c.zone_source_raw.map(lambda z: SAVANT_TO_ID[int(z)] if pd.notna(z) else np.nan)
    c["outside"] = c.zone_id.map(lambda z: int(z >= 9) if pd.notna(z) else np.nan)
    c["zone_x_center"] = c.zone_id.map(lambda z: CENTER[int(z)][0] if pd.notna(z) and z < 9 else np.nan)
    c["zone_y_center"] = c.zone_id.map(lambda z: CENTER[int(z)][1] if pd.notna(z) and z < 9 else np.nan)
    c["zone_dir"] = c.zone_id.map(lambda z: OUT_DIR.get(int(z), "inside") if pd.notna(z) else np.nan)
    c["count_available"] = c.balls.notna()
    def evid(s):
        try:
            return json.loads(s).get("pre_pitch_count_evidence", {}).get("available_at", "")
        except Exception:
            return ""
    c["count_evidence"] = c.context_enrichment_json.map(evid)
    keep = ["video_id", "pitch_uid", "game_pk", "game_date", "season", "pitch_type_normalized",
            "zone_source_raw", "zone_scheme", "zone_id", "outside", "zone_x_center", "zone_y_center", "zone_dir",
            "pitch_result_source", "balls", "strikes", "outs_when_up", "count_available", "count_evidence",
            "stand", "p_throws", "inning", "inning_topbot", "batter_mlbam_id",
            "source_dataset", "identity_method", "field_status", "retrieved_at_utc"]
    c = c[keep].rename(columns={"pitch_type_normalized": "pitch_type"})
    c.insert(2, "game_id", c.video_id.map(m.set_index("video_id").game_id))
    c.to_csv(LAB / "labels_context.csv", index=False)

    say(f"\nlabel 표 {len(c)}행 | zone 결측 {int((~zone_ok).sum())} | 볼카운트 있음 {int(c.count_available.sum())} ({c.count_available.mean():.1%})")
    say("판정 결과: " + repr(c.pitch_result_source.value_counts(dropna=False).to_dict()))
    for pt, g in c.groupby("pitch_type"):
        z = g.zone_id.value_counts().sort_index()
        say(f"\n[{pt}] {len(g)}개, game {g.game_id.nunique()}개, 바깥 zone 비율 {g.outside.mean():.1%}")
        say("zone_id 별: " + " ".join(f"{int(k)}:{v}" for k, v in z.items()))
        per = g.groupby("game_id").agg(n=("zone_id", "size"), zones=("zone_id", "nunique"))
        say(f"game 당 투구 중앙값 {per.n.median():.0f} | game 당 zone 수 중앙값 {per.zones.median():.0f} (최소 {per.zones.min()})")
    tab = c.dropna(subset=["zone_id"]).groupby(["pitch_type", "game_id", "zone_id"]).size().unstack(fill_value=0)
    tab.columns = [f"zone_{int(z)}" for z in tab.columns]
    tab.insert(0, "n", tab.sum(axis=1))
    tab.reset_index().to_csv(LAB / "label_audit_by_game.csv", index=False)
    (LAB / "label_audit.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "v2_pitcher_selector_v2_provisional_auto")
