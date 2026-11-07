"""
입력 준비: 기존 keypoint(v1 추출본)에 v2 manifest 의 식별 정보와 candidate_manifest 의 label·context 를 붙인다.

배경 (docs/decisions/D05_keypoint_version.md)
  - keypoint 는 처음 받은 GerritCole.zip(v1, 구간 선택 `auto`)을 그대로 쓴다.
  - v2 manifest(manifest_v2_full.csv)는 같은 6,131개 영상을 투수 선택기 v2 로 다시 추출한 결과의 manifest 라
    QC 열(qc_decision 등)은 v1 keypoint 와 맞지 않는다 → 식별 열만 가져온다.
  - candidate_manifest.csv 에 zone·볼카운트·판정 결과가 있다 → label 표는 pose 입력과 분리된 별도 파일로 만든다.

입력
  data/raw/manifest.csv                    v1 manifest (keypoint_file 경로 = data/raw 기준)
  data/raw/meta_v2/manifest_v2_full.csv    v2 manifest (pitch_uid, video_asset_id, game_pk, ...)
  data/raw/meta_v2/candidate_manifest.csv  label·context (zone_source_raw, balls, strikes, ...)
출력
  data/raw/manifest_ids.csv                v1 manifest + 식별 열 + 구종 수정 + raw 파일 sha256  ← 파이프라인 입력
  data/labels/labels_context.csv           투구별 label·context 표 (pose feature 에 넣지 말 것)
  data/labels/label_audit_by_game.csv      (구종, game_pk) × zone_id 개수
  data/labels/label_audit.txt              요약 로그
사용법: python prepare_inputs.py
"""
import hashlib, json
import numpy as np, pandas as pd
from config import ROOT

RAW = ROOT / "data" / "raw"; META = RAW / "meta_v2"; LAB = ROOT / "data" / "labels"
ID_COLS = ["pitch_uid", "video_asset_id", "game_pk", "pitcher_mlbam_id", "at_bat_number", "pitch_number"]
RAW_VERSION = "v1_segment_auto (GerritCole.zip, 2026-10-13 업로드)"

# ---------------------------------------------------------------- zone 정의
# Baseball Savant zone 번호 (포수 시점): 1~9 = strike zone 3×3 (1 좌상 … 9 우하), 11~14 = 바깥 (좌상·우상·좌하·우하)
# 분석용 zone_id 0~12: 안쪽 0~8 = raw 1~9, 바깥 9~12 = raw 11~14 (docs 의 설계 문서 표와 같은 순서)
SAVANT_TO_ID = {**{z: z - 1 for z in range(1, 10)}, 11: 9, 12: 10, 13: 11, 14: 12}
CENTER = {zid: ((zid % 3 - 1) * 2 / 3, (1 - zid // 3) * 2 / 3) for zid in range(9)}   # x: 좌→우, y: 위 +
OUT_DIR = {9: "upper_left", 10: "upper_right", 11: "lower_left", 12: "lower_right"}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    LAB.mkdir(parents=True, exist_ok=True)
    log = []; say = lambda *a: (print(*a), log.append(" ".join(str(x) for x in a)))
    v1 = pd.read_csv(RAW / "manifest.csv")
    v2 = pd.read_csv(META / "manifest_v2_full.csv", low_memory=False)
    cm = pd.read_csv(META / "candidate_manifest.csv", low_memory=False)
    for name, d in (("v2", v2), ("candidate", cm)):
        if set(d.video_id) != set(v1.video_id):
            raise ValueError(f"{name} manifest 의 video_id 집합이 v1 과 다르다")
    if v2.pitch_uid.duplicated().any():
        raise ValueError("pitch_uid 중복: 한 투구에 영상이 여러 개 → 집계 단위 처리를 다시 설계해야 함")

    # ------------------------------------------------ manifest_ids.csv
    m = v1.merge(v2[["video_id"] + ID_COLS], on="video_id", how="left", validate="one_to_one")
    m = m.merge(cm[["video_id", "pitch_type_normalized"]], on="video_id", how="left", validate="one_to_one")
    m["pitch_v1"] = m["pitch"]
    m["pitch"] = m["pitch_type_normalized"]          # candidate_manifest 의 구종이 v2 manifest 와 일치 → 이쪽을 기준으로
    fixed = m[m.pitch != m.pitch_v1]
    say(f"구종 수정 {len(fixed)}개: " + ", ".join(f"{r.video_id} {r.pitch_v1}→{r.pitch}" for r in fixed.itertuples()))
    m = m.drop(columns=["pitch_type_normalized"])
    m["group_source"] = "game_pk"
    # 날짜 proxy 와 game_pk 의 대응 확인
    g_per_date = m.groupby("date").game_pk.nunique().max(); d_per_game = m.groupby("game_pk").date.nunique().max()
    say(f"game_pk {m.game_pk.nunique()}개, 날짜 {m.date.nunique()}개, 날짜당 최대 game {g_per_date}, game 당 최대 날짜 {d_per_game}"
        + (" → 날짜 proxy 와 1:1" if g_per_date == 1 and d_per_game == 1 else " → 1:1 아님 (더블헤더 등)"))
    # raw keypoint 파일 무결성 기록
    m["raw_sha256"] = [sha256(RAW / f) if isinstance(f, str) and (RAW / f).exists() else "" for f in m.keypoint_file]
    m["raw_version"] = RAW_VERSION
    say(f"raw 파일 sha256 기록 {int((m.raw_sha256 != '').sum())} / {len(m)} (keypoint_file 없음 {int(m.keypoint_file.isna().sum())})")
    front = ["video_id", "pitch_uid", "video_asset_id", "play_id", "game_pk", "group_source", "pitcher", "pitcher_mlbam_id",
             "pitch", "pitch_v1", "date", "season", "at_bat_number", "pitch_number", "keypoint_file", "raw_sha256", "raw_version"]
    m = m[front + [c for c in m.columns if c not in front]]
    m.to_csv(RAW / "manifest_ids.csv", index=False)

    # ------------------------------------------------ labels_context.csv
    c = cm.copy()
    c["zone_source_raw"] = c.zone_source_raw.astype(int)
    bad = set(c.zone_source_raw) - set(SAVANT_TO_ID)
    if bad:
        raise ValueError(f"예상하지 못한 zone 번호: {bad}")
    c["zone_scheme"] = "savant_1-9_11-14_catcher_view"
    c["zone_id"] = c.zone_source_raw.map(SAVANT_TO_ID)
    c["outside"] = (c.zone_id >= 9).astype(int)
    c["zone_x_center"] = c.zone_id.map(lambda z: CENTER[z][0] if z < 9 else np.nan)
    c["zone_y_center"] = c.zone_id.map(lambda z: CENTER[z][1] if z < 9 else np.nan)
    c["zone_dir"] = c.zone_id.map(lambda z: OUT_DIR.get(z, "inside"))
    c["count_available"] = c.balls.notna()
    c["count_evidence"] = c.context_enrichment_json.map(lambda s: json.loads(s).get("pre_pitch_count_evidence", {}).get("available_at", ""))
    keep = ["video_id", "pitch_uid", "game_pk", "game_date", "season", "pitch_type_normalized",
            "zone_source_raw", "zone_scheme", "zone_id", "outside", "zone_x_center", "zone_y_center", "zone_dir",
            "pitch_result_source", "balls", "strikes", "outs_when_up", "count_available", "count_evidence",
            "stand", "p_throws", "inning", "inning_topbot", "batter_mlbam_id",
            "source_dataset", "identity_method", "field_status", "retrieved_at_utc"]
    c = c[keep].rename(columns={"pitch_type_normalized": "pitch_type"})
    c.to_csv(LAB / "labels_context.csv", index=False)

    # ------------------------------------------------ audit
    say(f"\nlabel 표 {len(c)}행 | zone 결측 {int(c.zone_id.isna().sum())} | 볼카운트 있음 {int(c.count_available.sum())} "
        f"({c.count_available.mean():.1%}, 모두 pre_pitch 근거)")
    say("판정 결과: " + c.pitch_result_source.value_counts().to_dict().__repr__() + "  ← picklebot 원천: 타자가 치지 않은 투구만")
    say("빈 context 열(전부 결측이라 label 표에서 뺌): on_1b/2b/3b, home/away_score, bat/fld_score, home/away_team, venue")
    for pt, g in c.groupby("pitch_type"):
        z = g.zone_id.value_counts().sort_index()
        say(f"\n[{pt}] {len(g)}개, game {g.game_pk.nunique()}개, 바깥 zone 비율 {g.outside.mean():.1%}")
        say("zone_id 별: " + " ".join(f"{int(k)}:{v}" for k, v in z.items()))
        per = g.groupby("game_pk").agg(n=("zone_id", "size"), zones=("zone_id", "nunique"))
        say(f"game 당 투구 중앙값 {per.n.median():.0f} | game 당 zone 수 중앙값 {per.zones.median():.0f} (최소 {per.zones.min()})")
        say("zone 별 등장 game 수: " + " ".join(f"{int(k)}:{v}" for k, v in g.groupby("zone_id").game_pk.nunique().items()))
    tab = c.groupby(["pitch_type", "game_pk", "zone_id"]).size().unstack(fill_value=0)
    tab.columns = [f"zone_{int(z)}" for z in tab.columns]
    tab.insert(0, "n", tab.sum(axis=1))
    tab.reset_index().to_csv(LAB / "label_audit_by_game.csv", index=False)
    (LAB / "label_audit.txt").write_text("\n".join(log), encoding="utf-8")


if __name__ == "__main__":
    main()
