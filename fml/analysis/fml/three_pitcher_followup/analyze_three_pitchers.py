"""고정 RQ3 학습 표본과 기존 전처리 결과를 연결해 세 투수의 RQ1·RQ2를 비교한다."""

from __future__ import annotations

import argparse
import copy
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import csv
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import time
import urllib.request
import urllib.parse

import numpy as np
import pandas as pd


HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
PROJECT = REPO_ROOT
PLAYERS = {
    "Cole": ("GerritCole_v2_no_affine", "gerrit_cole_v2", 543037),
    "Ohtani": ("TimeSeriesProject_ohtani", "shohei_ohtani_v2", 660271),
    "Darvish": ("TimeSeriesProject_darvish", "yu_darvish_v2", 506433),
}
OUTPUT = REPO_ROOT / "fml_followup_output"
FEATURES = [
    "throw_elbow_angle", "lead_knee_angle", "throw_shoulder_angle", "proj_trunk_tilt_deg",
    "bc_throw_wrist_x", "bc_throw_wrist_y", "shoulder_dx", "spd_throw_wrist", "throw_wrist_pelvis_dist",
]
TITLES = [
    "Right elbow angle", "Left knee angle", "Right shoulder angle", "Projected trunk tilt",
    "Wrist x relative to pelvis", "Wrist y relative to pelvis", "Projected shoulder width",
    "Right wrist speed", "Wrist–pelvis distance",
]
UNITS = ["degrees"] * 4 + ["torso lengths"] * 3 + ["torso lengths/s", "torso lengths"]
COLORS = {"Cole": "#2474A6", "Ohtani": "#D66B23", "Darvish": "#298758"}


def load_csv(path: Path) -> list[dict]:
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def player_locks() -> dict:
    return json.loads((HERE / "selection_locks.json").read_text(encoding="utf-8"))


def run_directory(player: str) -> Path:
    folder, run, _ = PLAYERS[player]
    return PROJECT / "data/preprocessed" / folder / "data/runs" / run


def fetch_game(game: str) -> tuple[str, int]:
    """학습 경기만 조회하며 투구 play_id와 투수 ID, 구종, zone을 보존한다."""
    target = OUTPUT / "inputs/official_train_games" / f"{game}.json"
    if target.exists():
        return game, len(json.loads(target.read_text(encoding="utf-8"))["allPlays"])
    fields = "allPlays,matchup,pitcher,id,about,atBatIndex,playEvents,playId,isPitch,pitchNumber,details,type,code,pitchData,zone"
    url = f"https://statsapi.mlb.com/api/v1/game/{game}/playByPlay?fields={fields}"
    for attempt in range(3):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "BaseballResearch/1.0"})
            with urllib.request.urlopen(request, timeout=40) as response:
                data = json.load(response)
            if not data.get("allPlays"):
                raise ValueError(f"경기 투구 기록 없음: {game}")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(".part")
            temporary.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            temporary.replace(target)
            return game, len(data["allPlays"])
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2 * (attempt + 1))
    raise AssertionError("unreachable")


def official_index(games: set[str]) -> dict:
    index = {}
    for game in sorted(games):
        path = OUTPUT / "inputs/official_train_games" / f"{game}.json"
        data = json.loads(path.read_text(encoding="utf-8"))
        for appearance in data["allPlays"]:
            pitcher = appearance.get("matchup", {}).get("pitcher", {}).get("id")
            for event in appearance.get("playEvents", []):
                if not event.get("isPitch") or not event.get("playId"):
                    continue
                key = event["playId"]
                value = {
                    "game_pk": game, "pitcher_mlbam_id": pitcher,
                    "pitch_type_official": event.get("details", {}).get("type", {}).get("code"),
                    "zone_official": event.get("pitchData", {}).get("zone"),
                    "at_bat_index": appearance.get("about", {}).get("atBatIndex"),
                    "pitch_number": event.get("pitchNumber"),
                }
                if key in index and index[key] != value:
                    raise ValueError(f"중복 공식 play_id: {key}")
                index[key] = value
    return index


def audit(fetch: bool) -> None:
    locks = player_locks()
    games = {row["game_pk"] for lock in locks.values() for row in lock["game_assignments"] if row["split"] == "train"}
    print(f"공식 기록 확인 대상 학습 경기 {len(games)}개", flush=True)
    if fetch:
        with ThreadPoolExecutor(max_workers=4) as pool:
            futures = {pool.submit(fetch_game, game): game for game in sorted(games)}
            for count, future in enumerate(as_completed(futures), 1):
                future.result()
                if count % 30 == 0 or count == len(games):
                    print(f"공식 경기 기록 {count}/{len(games)}", flush=True)
    missing = [g for g in games if not (OUTPUT / "inputs/official_train_games" / f"{g}.json").exists()]
    if missing:
        raise ValueError(f"공식 경기 기록 미확보 {len(missing)}개. --fetch로 받은 뒤 실행하세요.")
    official = official_index(games)
    tables = OUTPUT / "tables"
    tables.mkdir(exist_ok=True)
    summaries = []
    for player, lock in locks.items():
        run = run_directory(player)
        selection = load_csv(run / "s1_selection.csv")
        by_uid = {row["pitch_uid"]: row for row in selection}
        if len(by_uid) != len(selection):
            raise ValueError(f"중복 로컬 투구 ID: {player}")
        assignments = {row["game_pk"]: row["split"] for row in lock["game_assignments"]}
        train_games = {g for g, split in assignments.items() if split == "train"}
        events = {row["video_id"]: row for row in load_csv(run / "s4_events.csv")}
        labels = {row["pitch_uid"]: row for row in load_csv(run.parents[1] / "labels/labels_context.csv")}
        with np.load(run / "features/features_ts.npz", allow_pickle=False) as values:
            feature_ids = set(values["video_id"].astype(str))
        records = []
        for uid in lock["eligible_pitch_uids"]:
            if uid not in by_uid:
                raise ValueError(f"고정 투구 ID 로컬 자료 없음: {player} {uid}")
            source = by_uid[uid]
            found = official.get(source["play_id"])
            if found is None or found["game_pk"] not in train_games:
                continue
            if found["pitcher_mlbam_id"] != PLAYERS[player][2]:
                raise ValueError(f"투수 ID 불일치: {uid}")
            video = source["video_id"]
            event = events.get(video, {})
            label = labels.get(uid, {})
            pkh_fs = float(event.get("d_pkh_fs_ms") or "nan")
            fs_br = float(event.get("d_fs_br_ms") or "nan")
            original_zone = int(float(label["zone_source_raw"])) if label.get("zone_source_raw") else None
            records.append({
                "player": player, "pitch_uid": uid, "video_id": video,
                "play_id": source["play_id"], "game_pk": found["game_pk"], "split": "train",
                "season": source["season"], "pitch_type_local": source["pitch_type"],
                "pitch_type_official": found["pitch_type_official"],
                "zone_official": found["zone_official"], "zone_local": original_zone,
                "zone_match": found["zone_official"] == original_zone,
                "type_match": found["pitch_type_official"] == source["pitch_type"],
                "feature_available": video in feature_ids, "event_available": bool(event),
                "pkh_fs_ms": pkh_fs, "fs_br_ms": fs_br,
                "fs_long_tail_flag": bool(np.isfinite(fs_br) and fs_br > 250),
                "fs_method": event.get("fs_method"),
            })
        frame = pd.DataFrame(records)
        expected = len(train_games)
        if frame.game_pk.nunique() != expected:
            raise ValueError(f"학습 경기 연결 누락: {player} {frame.game_pk.nunique()}/{expected}")
        frame.to_csv(tables / f"{player.lower()}_train_identity.csv", index=False, encoding="utf-8-sig")
        for pitch_type, group in frame.groupby("pitch_type_local"):
            summaries.append({
                "player": player, "pitch_type": pitch_type, "train_pitches": len(group),
                "train_games": group.game_pk.nunique(), "feature_available": int(group.feature_available.sum()),
                "zone_mismatches": int((~group.zone_match).sum()), "type_mismatches": int((~group.type_match).sum()),
                "fs_long_tail_count": int(group.fs_long_tail_flag.sum()),
                "pkh_fs_median_ms": group.pkh_fs_ms.median(), "fs_br_median_ms": group.fs_br_ms.median(),
            })
        print(player, len(frame), "학습 투구", frame.game_pk.nunique(), "경기", "구종", dict(Counter(frame.pitch_type_local)), flush=True)
    pd.DataFrame(summaries).to_csv(tables / "input_audit.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


def fetch_statcast(player: str) -> Path:
    """RQ3와 같은 공식 위치 원천을 확보한다. 분석은 고정 학습 투구에만 제한한다."""
    target = OUTPUT / "inputs/statcast" / f"{player.lower()}_ff_si_2018_2023.csv"
    if target.exists():
        return target
    query = urllib.parse.urlencode({
        "all": "true", "type": "details", "player_type": "pitcher", "hfPT": "FF|SI|",
        "pitchers_lookup[]": str(PLAYERS[player][2]), "game_date_gt": "2018-01-01",
        "game_date_lt": "2023-12-31", "group_by": "name", "sort_col": "pitches",
        "sort_order": "desc", "min_pitches": "0", "min_results": "0",
    })
    url = "https://baseballsavant.mlb.com/statcast_search/csv?" + query
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv"})
    with urllib.request.urlopen(request, timeout=120) as response:
        data = response.read()
    reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
    required = {"game_pk", "zone", "pitcher", "pitch_number", "at_bat_number"}
    if reader.fieldnames is None or not required.issubset(reader.fieldnames):
        preview = data[:120].decode("utf-8", errors="replace")
        raise ValueError(f"Statcast CSV 응답 형식 오류: {player}, {preview!r}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(data)
    target.with_suffix(".request.json").write_text(json.dumps({
        "url": url, "sha256": hashlib.sha256(data).hexdigest(),
        "used_partition": "locked train only", "source": "Baseball Savant Statcast",
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(player, "Statcast downloaded", len(data), "bytes", flush=True)
    return target


def labels(fetch: bool) -> None:
    locks = player_locks()
    if fetch:
        with ThreadPoolExecutor(max_workers=3) as pool:
            for result in pool.map(fetch_statcast, PLAYERS):
                print("SOURCE", result.name, flush=True)
    summaries = []
    for player, lock in locks.items():
        filename = OUTPUT / "tables" / f"{player.lower()}_train_identity.csv"
        frame = pd.read_csv(filename, dtype={"game_pk": str, "pitch_uid": str})
        games = set(frame.game_pk)
        official = official_index(games)
        keys = {}
        for row in frame.itertuples():
            found = official[row.play_id]
            key = (row.game_pk, int(found["at_bat_index"]) + 1, int(found["pitch_number"]), PLAYERS[player][2])
            if key in keys:
                raise ValueError(f"중복 공식 투구 식별키: {player} {key}")
            keys[key] = row.pitch_uid
        records = {}
        with (OUTPUT / "inputs/statcast" / f"{player.lower()}_ff_si_2018_2023.csv").open(encoding="utf-8-sig", newline="") as stream:
            for source in csv.DictReader(stream):
                game = source.get("game_pk", "")
                if game not in games:
                    continue
                key = (game, int(source["at_bat_number"]), int(source["pitch_number"]), int(source["pitcher"]))
                if key not in keys:
                    continue
                uid = keys[key]
                if uid in records:
                    raise ValueError(f"Statcast 투구 식별 중복: {uid}")
                records[uid] = {
                    "zone": int(float(source["zone"])) if source.get("zone") else np.nan,
                    "pitch_type": source["pitch_type"], "game_date": source["game_date"],
                }
        missing = set(frame.pitch_uid) - set(records)
        if missing:
            raise ValueError(f"{player}: 고정 학습 투구 Statcast 연결 누락 {len(missing)}개")
        frame["zone_statcast"] = frame.pitch_uid.map(lambda uid: records[uid]["zone"])
        frame["statcast_type_match"] = [records[r.pitch_uid]["pitch_type"] == r.pitch_type_official for r in frame.itertuples()]
        if not frame.statcast_type_match.all():
            raise ValueError(f"{player}: 공식 원천 간 구종 불일치")
        frame["statcast_game_date"] = frame.pitch_uid.map(lambda uid: records[uid]["game_date"])
        frame["statcast_local_zone_match"] = frame.zone_statcast.eq(frame.zone_local)
        frame["statcast_statsapi_zone_match"] = frame.zone_statcast.eq(frame.zone_official)
        frame.to_csv(filename, index=False, encoding="utf-8-sig")
        for pitch_type, group in frame.groupby("pitch_type_local"):
            summaries.append({"player": player, "pitch_type": pitch_type, "train_pitches": len(group),
                              "statcast_joined": len(group), "local_zone_mismatch": int((~group.statcast_local_zone_match).sum()),
                              "statsapi_zone_mismatch": int((~group.statcast_statsapi_zone_match).sum())})
    pd.DataFrame(summaries).to_csv(OUTPUT / "tables/label_source_audit.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)


def existing_modules():
    """기존 전처리의 정렬 함수와 기존 분석의 재표집·가중 집계 함수를 재사용한다."""
    code = PROJECT / "data/preprocessed/TimeSeriesProject_ohtani/preprocessing"
    sys.path.insert(0, str(code))
    sys.path.insert(0, str(HERE.parent / "cole_methods"))
    import config
    import ts_common
    import s5_ref_align
    import s7_dba_align
    from compare_event_dba import sample_without_bridging
    from summarize_reference_sensitivity import equal_game_profile
    return config, ts_common, s5_ref_align, s7_dba_align, sample_without_bridging, equal_game_profile


def load_features(run: Path, filename: str) -> dict:
    with np.load(run / "features" / filename, allow_pickle=False) as archive:
        names = archive["feature_names"].tolist()
        columns = [names.index(name) for name in FEATURES]
        values = archive["X"][:, columns].copy()
        valid = np.isfinite(values)
        if "valid_mask" in archive.files:
            valid &= archive["valid_mask"][:, columns]
        interpolated = archive["interp_mask"][:, columns].copy() if "interp_mask" in archive.files else np.zeros_like(valid)
        timestamps = archive["timestamps_sec"].copy() if "timestamps_sec" in archive.files else None
        return {
            "ids": archive["video_id"].astype(str), "offsets": np.r_[0, np.cumsum(archive["length"])],
            "X": values, "valid": valid, "interp": interpolated,
            "timestamps": timestamps,
        }


def profiles(player: str, workers: int) -> None:
    config, tc, s5, s7, sample, equal_game_profile = existing_modules()
    os.environ["TS_WORKERS"] = str(workers)
    run = run_directory(player)
    identity = pd.read_csv(OUTPUT / "tables" / f"{player.lower()}_train_identity.csv", dtype={"game_pk": str})
    identity = identity.loc[identity.pitch_type_local.eq("FF")].sort_values("video_id")
    smooth = load_features(run, "features_ts.npz")
    raw = load_features(run, "features_ts_nosmooth.npz")
    if not np.array_equal(smooth["ids"], raw["ids"]) or not np.array_equal(smooth["offsets"], raw["offsets"]):
        raise ValueError("평활화 전후 투구 목록과 원래 행 수가 다릅니다.")
    lookup = {video: i for i, video in enumerate(smooth["ids"])}
    all_pose = tc.load_pose(run / "pose.npz")
    events = pd.read_csv(run / "s4_events.csv").set_index("video_id")
    safe = []
    eligibility = []
    for row in identity.itertuples():
        reasons = []
        if row.video_id not in lookup or row.video_id not in all_pose:
            reasons.append("no_precomputed_feature_or_normalized_pose")
        if row.video_id not in events.index:
            reasons.append("no_event")
        if not reasons:
            event = events.loc[row.video_id]
            pose = all_pose[row.video_id]
            kept = np.flatnonzero(pose["frame_keep"])
            indices = event[["pkh_idx", "fs_idx", "br_idx"]].to_numpy(dtype=float)
            if not np.isfinite(indices).all() or not (np.diff(indices) > 0).all():
                reasons.append("invalid_pkh_fs_br_order")
            elif len(kept) < 2 or indices[0] < 0 or indices[-1] >= len(pose["A"]):
                reasons.append("invalid_pose_span")
            else:
                segment = pose["A"][kept[0]:kept[-1] + 1]
                filled = tc.fill_nan_time(segment.reshape(len(segment), -1))
                if not np.isfinite(filled).all():
                    reasons.append("unavailable_alignment_coordinate_channel")
            if not reasons:
                safe.append(row.video_id)
        eligibility.append({"player": player, "video_id": row.video_id, "pitch_uid": row.pitch_uid,
                            "game_pk": row.game_pk, "pre_alignment_eligible": not reasons,
                            "reason": "|".join(reasons)})
    pd.DataFrame(eligibility).to_csv(OUTPUT / "tables" / f"{player.lower()}_alignment_eligibility.csv", index=False, encoding="utf-8-sig")
    pose = {v: all_pose[v] for v in safe}
    del all_pose
    ev = events.loc[safe].copy()
    candidates = []
    for video in safe:
        row = ev.loc[video]
        indices = row[["onset_idx", "pkh_idx", "fs_idx", "br_idx"]].to_numpy(dtype=float)
        if bool(row["use_phase_norm"]) and bool(row["ok_fs"]) and np.isfinite(indices).all() and (np.diff(indices) > 0).all():
            candidates.append(video)
    if not candidates:
        raise ValueError(f"{player}: 기존 규칙에 맞는 학습 기준 클립이 없습니다.")
    reference = min(candidates, key=lambda v: (int(pose[v]["frame_keep"].sum()), v))
    cfg = copy.deepcopy(config.DEFAULTS)
    kept = np.flatnonzero(pose[reference]["frame_keep"])
    first, last = int(kept[0]), int(kept[-1])
    reference_array = tc.fill_nan_time(pose[reference]["A"][first:last + 1].reshape(last - first + 1, -1))
    reference_events = {e: int(ev.loc[reference, f"{e}_idx"]) - first for e in tc.EVENTS}
    pid = str(ev.iloc[0].pitcher_id)
    print(player, "train FF", len(identity), "alignable", len(safe), "reference", reference, "length", len(reference_array), flush=True)
    aligned = tc.pmap(s5.align_one, [(v, pid, pose[v]["A"], pose[v]["frame_keep"], ev.loc[v]) for v in safe],
                     initializer=s5._init, initargs=({pid: (reference_array, reference_events)}, cfg["stage5"]["maxstep"]))
    initial = pd.DataFrame([item[0] for item in aligned]).set_index("video_id")
    initial_paths = {v: item[1] for v, item in zip(safe, aligned)}
    cutoff = float(initial.dtw_cost.quantile(cfg["stage5"]["ok_cost_quantile"]))
    tolerance = pd.Series({v: config.frames(cfg["stage5"]["ok_tol_sec"], pose[v]["fps"]) for v in safe})
    member_mask = initial.pkh_ref_err.abs().le(tolerance) & initial.br_ref_err.abs().le(tolerance) & initial.dtw_cost.le(cutoff)
    members = initial.index[member_mask].tolist()
    if len(members) < cfg["stage7"]["min_members"]:
        raise ValueError(f"{player}: 학습 template 표본 부족 {len(members)}개")
    stage = OUTPUT / "arrays"
    stage.mkdir(exist_ok=True)
    checkpoint = stage / f"{player.lower()}_train_dba.npz"
    source_hash = hashlib.sha256("\n".join(identity.video_id).encode()).hexdigest()
    if checkpoint.exists():
        with np.load(checkpoint, allow_pickle=False) as saved:
            if str(saved["source_cohort_hash"]) != source_hash:
                raise ValueError("저장된 template의 학습 표본이 다릅니다.")
            template = saved["template"]
            knots = dict(zip(tc.EVENTS, saved["events"].astype(int)))
            members = saved["members"].astype(str).tolist()
            history = saved["history"]
            chosen = int(saved["chosen_iteration"])
    else:
        def report(message):
            print(player, message, flush=True)
        template, knots, history, chosen = s7.make_template(pose, members, ev, initial_paths, cfg, report)
        np.savez_compressed(checkpoint, template=template, events=np.array([knots[e] for e in tc.EVENTS]),
                            members=np.array(members), history=np.array(history), chosen_iteration=chosen,
                            source_cohort_hash=np.array(source_hash))
    knots_array = np.array([knots[e] for e in ("pkh", "fs", "br")])
    if not (knots_array >= 0).all() or not (np.diff(knots_array) > 0).all():
        raise ValueError(f"{player}: PKH→FS→BR 기준점 순서를 확보하지 못했습니다: {knots}")
    aligned = s7.align_clips(template, pose, safe, cfg)
    paths = {v: item[0] for v, item in zip(safe, aligned)}
    costs = np.array([item[1] for item in aligned])
    cutoff = float(np.quantile(costs, cfg["stage5"]["ok_cost_quantile"]))
    grid = np.linspace(0, 2, 61)
    queries = np.interp(grid, [0, 1, 2], knots_array)
    values = {method: [] for method in ("DBA", "Event", "DBA_nosmooth")}
    metadata = []
    qc_rows = []
    time_maps = []
    for video, cost in zip(safe, costs):
        path = paths[video]
        event = ev.loc[video]
        errors = {e: tc.map_event_to_ref(path, event[f"{e}_idx"]) - knots[e] for e in ("pkh", "fs", "br")}
        passed = np.isfinite(errors["pkh"]) and np.isfinite(errors["br"]) and abs(errors["pkh"]) <= tolerance[video] and abs(errors["br"]) <= tolerance[video] and cost <= cutoff
        qc_rows.append({"player": player, "video_id": video, "dtw_cost": cost, "dba_qc_pass": bool(passed), **{f"{e}_error_reference_frames": value for e, value in errors.items()}})
        if not passed:
            continue
        j = lookup[video]
        lo, hi = map(int, smooth["offsets"][j:j + 2])
        times = smooth["timestamps"][lo:hi]
        if len(times) != len(pose[video]["A"]) or np.any(path < 0) or np.any(path >= len(times)):
            raise ValueError(f"좌표와 특징 행 연결 오류: {video}")
        indices = event[["pkh_idx", "fs_idx", "br_idx"]].to_numpy(dtype=int)
        if np.any(np.diff(times) <= 0) or not np.allclose(times[indices], event[["t_pkh", "t_fs", "t_br"]].to_numpy(dtype=float), atol=0.00006):
            raise ValueError(f"원래 이벤트 시각 연결 오류: {video}")
        target_time = np.interp(grid, [0, 1, 2], times[indices])
        for method, features in (("DBA", smooth), ("Event", smooth), ("DBA_nosmooth", raw)):
            if method == "Event":
                x, _, _ = sample(times, features["X"][lo:hi], features["valid"][lo:hi], features["interp"][lo:hi], target_time)
            else:
                x, _, _ = sample(np.arange(len(path), dtype=float), features["X"][lo:hi][path], features["valid"][lo:hi][path], features["interp"][lo:hi][path], queries)
            values[method].append(x)
        time_maps.append(np.interp(queries, np.arange(len(path)), times[path]))
        source = identity.loc[identity.video_id.eq(video)].iloc[0]
        metadata.append({"player": player, "video_id": video, "game_pk": str(source.game_pk),
                         "pitch_uid": source.pitch_uid, "zone_official": source.zone_official,
                         "zone_local": source.zone_local, "season": source.season,
                         "pkh_fs_ms": float(1000 * (times[indices[1]] - times[indices[0]])),
                         "fs_br_ms": float(1000 * (times[indices[2]] - times[indices[1]])),
                         "fs_long_tail_flag": bool(source.fs_long_tail_flag)})
    pd.DataFrame(qc_rows).to_csv(OUTPUT / "tables" / f"{player.lower()}_dba_qc.csv", index=False, encoding="utf-8-sig")
    meta = pd.DataFrame(metadata)
    if meta.empty:
        raise ValueError(f"{player}: DBA 품질 조건 통과 표본이 없습니다.")
    meta.to_csv(OUTPUT / "tables" / f"{player.lower()}_profile_sample.csv", index=False, encoding="utf-8-sig")
    arrays = {method: np.stack(items) for method, items in values.items()}
    np.savez_compressed(stage / f"{player.lower()}_profiles.npz", **arrays,
                        video_id=meta.video_id.to_numpy(dtype=str), game_pk=meta.game_pk.to_numpy(dtype=str),
                        source_time=np.stack(time_maps), phase_grid=grid, feature_names=np.array(FEATURES))
    print(player, "RQ1 profile sample", len(meta), "pitches", meta.game_pk.nunique(), "games", flush=True)


def setup_plots():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 11, "axes.titlesize": 12, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.facecolor": "white"})
    (OUTPUT / "figures").mkdir(exist_ok=True)
    return plt


def load_profile_data() -> dict:
    data = {}
    for player in PLAYERS:
        meta = pd.read_csv(OUTPUT / "tables" / f"{player.lower()}_profile_sample.csv", dtype={"game_pk": str})
        identity = pd.read_csv(OUTPUT / "tables" / f"{player.lower()}_train_identity.csv", dtype={"game_pk": str})
        if "zone_statcast" not in identity:
            raise ValueError("먼저 공식 Statcast 학습 라벨 대조를 완료하세요.")
        meta = meta.drop(columns=["zone_official", "zone_local"]).merge(
            identity[["pitch_uid", "zone_statcast"]], on="pitch_uid", how="left", validate="one_to_one")
        if meta.zone_statcast.isna().any():
            raise ValueError("공식 학습 zone 누락")
        with np.load(OUTPUT / "arrays" / f"{player.lower()}_profiles.npz", allow_pickle=False) as archive:
            assert np.array_equal(archive["video_id"], meta.video_id.to_numpy())
            arrays = {name: archive[name].copy() for name in ("DBA", "Event", "DBA_nosmooth")}
        data[player] = {"meta": meta, "arrays": arrays, "identity": identity}
    return data


def summarize_rq1(data: dict) -> None:
    _, _, _, _, _, equal_game_profile = existing_modules()
    plt = setup_plots()
    phase_rows = []
    contrast_rows = []
    cached = {}
    for player, item in data.items():
        games = item["meta"].game_pk.to_numpy()
        arrays = item["arrays"]
        cached[player] = equal_game_profile(arrays["DBA"], games)
        for method, values in arrays.items():
            result = equal_game_profile(values, games)
            for j, feature in enumerate(FEATURES):
                for phase, region in (("PKH_FS", slice(0, 30)), ("FS_BRproxy", slice(30, 60))):
                    phase_rows.append({
                        "player": player, "method": method, "feature": feature, "unit": UNITS[j], "phase": phase,
                        "pitches": len(values), "games": len(set(games)),
                        "min_valid_pitches": int(result["n_pitch"][region, j].min()),
                        "total_rms_sd": float(np.sqrt(np.nanmean(result["total_sd"][region, j] ** 2))),
                        "within_rms_sd": float(np.sqrt(np.nanmean(result["within_variance"][region, j]))),
                        "between_rms_sd": float(np.sqrt(np.nanmean(result["between_variance"][region, j]))),
                    })
        shared = np.logical_and.reduce([np.isfinite(x) for x in arrays.values()])
        rng = np.random.default_rng(20261120)
        for method, values in arrays.items():
            matched = np.where(shared, values, np.nan)
            differences = []
            for game in sorted(set(games)):
                group = matched[games == game]
                count = np.isfinite(group).sum(axis=0)
                mean = np.divide(np.nansum(group, axis=0), count, out=np.full(count.shape, np.nan), where=count > 0)
                variance = np.divide(np.nansum((group - mean) ** 2, axis=0), count,
                                     out=np.full(count.shape, np.nan), where=count > 0)
                before = np.sqrt(np.nanmean(variance[:30], axis=0))
                after = np.sqrt(np.nanmean(variance[30:60], axis=0))
                differences.append(after - before)
            differences = np.stack(differences)
            bootstrap = rng.integers(0, len(differences), size=(4000, len(differences)))
            means = np.nanmean(differences[bootstrap], axis=1)
            lower, upper = np.nanquantile(means, [0.025, 0.975], axis=0)
            for j, feature in enumerate(FEATURES):
                contrast_rows.append({"player": player, "method": method, "feature": feature,
                                      "unit": UNITS[j], "games": len(differences),
                                      "after_minus_before_within_rms_sd": float(np.nanmean(differences[:, j])),
                                      "ci95_low": lower[j], "ci95_high": upper[j]})
    pd.DataFrame(phase_rows).to_csv(OUTPUT / "tables/rq1_phase_variability.csv", index=False, encoding="utf-8-sig")
    contrasts = pd.DataFrame(contrast_rows)
    contrasts.to_csv(OUTPUT / "tables/rq1_method_sensitivity.csv", index=False, encoding="utf-8-sig")
    for selection, filename, size in ((list(range(9)), "rq1_all_nine_mean_sd.png", (15, 11)),
                                      ([0, 1], "rq1_elbow_knee_mean_sd.png", (13, 5))):
        rows = 3 if len(selection) == 9 else 1
        columns = 3 if len(selection) == 9 else 2
        fig, axes = plt.subplots(rows, columns, figsize=size, layout="constrained", squeeze=False)
        for ax, j in zip(axes.flat, selection):
            ax.axvspan(1, 2, color="#F1DBB8", alpha=0.28)
            for player in PLAYERS:
                profile = cached[player]
                mean, sd = profile["mean"][:, j], profile["total_sd"][:, j]
                ax.fill_between(np.linspace(0, 2, 61), mean - sd, mean + sd, color=COLORS[player], alpha=0.11)
                ax.plot(np.linspace(0, 2, 61), mean, color=COLORS[player], label=player, linewidth=1.8)
            ax.set(title=TITLES[j], ylabel=UNITS[j], xticks=[0, 1, 2], xticklabels=["PKH", "FS", "BR*"])
            ax.grid(alpha=0.13)
        axes.flat[0].legend(frameon=False, fontsize=10)
        counts = " · ".join(f"{p} {len(data[p]['meta'])} pitches/{data[p]['meta'].game_pk.nunique()} games" for p in PLAYERS)
        fig.suptitle("Training four-seam fastballs · Mean ± 1 SD on each player's train-only DBA axis\n" + counts, fontsize=13)
        fig.supxlabel("Aligned phase with equal display widths · Original elapsed time is analyzed separately · Shaded late phase is exploratory", fontsize=10)
        fig.savefig(OUTPUT / "figures" / filename, dpi=170)
        plt.close(fig)
    table = pd.DataFrame(phase_rows)
    fig, axes = plt.subplots(3, 3, figsize=(15, 10), layout="constrained")
    for j, ax in enumerate(axes.flat):
        for player in PLAYERS:
            rows = table.loc[table.player.eq(player) & table.method.eq("DBA") & table.feature.eq(FEATURES[j])]
            heights = [rows.loc[rows.phase.eq(phase), "total_rms_sd"].iloc[0] for phase in ("PKH_FS", "FS_BRproxy")]
            ax.plot([0, 1], heights, marker="o", color=COLORS[player], label=player)
        ax.set(title=TITLES[j], ylabel=UNITS[j], xticks=[0, 1], xticklabels=["PKH–FS", "FS–BR*"])
        ax.grid(axis="y", alpha=0.15)
    axes.flat[0].legend(frameon=False)
    fig.suptitle("Pitch-to-pitch variability by phase · RMS of pointwise total SD\nGame-equal weighting · Post-foot-strike values are exploratory", fontsize=14)
    fig.savefig(OUTPUT / "figures/rq1_phase_variability.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    methods = ["DBA", "Event", "DBA_nosmooth"]
    for j, ax in enumerate(axes):
        ax.axhline(0, color="#999999", linewidth=0.9)
        for pi, player in enumerate(PLAYERS):
            values = contrasts.loc[contrasts.player.eq(player) & contrasts.feature.eq(FEATURES[j])].set_index("method").loc[methods]
            x = np.arange(3) + (pi - 1) * 0.12
            y = values.after_minus_before_within_rms_sd.to_numpy()
            ax.errorbar(x, y, yerr=np.stack([y - values.ci95_low, values.ci95_high - y]), color=COLORS[player], marker="o", capsize=3, label=player)
        ax.set(title=TITLES[j], ylabel="Late minus early within-game RMS SD (degrees)",
               xticks=range(3), xticklabels=["DBA", "Event", "DBA, unsmoothed"])
        ax.grid(axis="y", alpha=0.15)
    axes[0].legend(frameon=False)
    fig.suptitle("Alignment and smoothing sensitivity · Identical pointwise-valid data\nGame bootstrap 95% intervals · Templates and detected events held fixed", fontsize=13)
    fig.savefig(OUTPUT / "figures/rq1_method_sensitivity.png", dpi=170)
    plt.close(fig)
    duration_rows = []
    fig, axes = plt.subplots(1, 2, figsize=(13, 5), layout="constrained")
    for player, item in data.items():
        identity = item["identity"].loc[item["identity"].pitch_type_local.eq("FF")]
        for j, name in enumerate(("pkh_fs_ms", "fs_br_ms")):
            values = identity[name].to_numpy(dtype=float)
            keep = np.isfinite(values) & (values > 0)
            subset = identity.loc[keep]
            weights = 1 / subset.groupby("game_pk")["game_pk"].transform("size").to_numpy()
            axes[j].hist(values[keep], bins=np.linspace(0, 1500 if j == 0 else 1100, 40), weights=weights,
                         density=True, histtype="step", linewidth=1.7, color=COLORS[player], label=player)
            duration_rows.append({"player": player, "phase": name, "pitches": int(keep.sum()),
                                  "median_ms": float(np.median(values[keep])),
                                  "q25_ms": float(np.quantile(values[keep], 0.25)), "q75_ms": float(np.quantile(values[keep], 0.75))})
    axes[1].axvline(250, color="#777777", linestyle="--", label="250 ms diagnostic flag")
    for ax, title in zip(axes, ("PKH to detected foot strike", "Detected foot strike to estimated release")):
        ax.set(title=title, xlabel="Original timestamp duration (ms)", ylabel="Game-weighted density")
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle("Original event durations · All timestamp-available training FF pitches\nLong FS–BR* durations are a diagnostic flag, with the event definition held fixed", fontsize=13)
    fig.savefig(OUTPUT / "figures/original_event_durations.png", dpi=170)
    plt.close(fig)
    pd.DataFrame(duration_rows).to_csv(OUTPUT / "tables/original_event_durations.csv", index=False, encoding="utf-8-sig")


def holm_adjust(pvalues: np.ndarray) -> np.ndarray:
    order = np.argsort(pvalues)
    adjusted = np.empty(len(pvalues))
    adjusted[order] = np.minimum(1, np.maximum.accumulate(pvalues[order] * np.arange(len(pvalues), 0, -1)))
    return adjusted


def pair_test(meta: pd.DataFrame, values: np.ndarray, seed: int) -> tuple[list, list]:
    """같은 경기의 투구쌍을 비교하고 투구 단위로 zone을 순열한다."""
    rng = np.random.default_rng(seed)
    observed = []
    game_records = []
    null = np.zeros((9999, 3))
    same_means, different_means = [], []
    used_games = []
    for game, positions in meta.groupby("game_pk", sort=True).indices.items():
        positions = np.asarray(positions)
        zones = meta.iloc[positions].zone_statcast.to_numpy(dtype=int)
        left, right = np.triu_indices(len(positions), 1)
        same = zones[left] == zones[right]
        n_same, n_different = int(same.sum()), int((~same).sum())
        if n_same == 0 or n_different == 0:
            continue
        x = values[positions]
        trajectories = np.sqrt(np.mean((x[left] - x[right]) ** 2, axis=1))
        duration = meta.iloc[positions].pkh_fs_ms.to_numpy(dtype=float)
        distances = np.column_stack([trajectories, np.abs(duration[left] - duration[right])])
        sm, dm = distances[same].mean(axis=0), distances[~same].mean(axis=0)
        observed.append(dm - sm)
        same_means.append(sm)
        different_means.append(dm)
        used_games.append(game)
        game_records.append({"game_pk": game, "pitches": len(positions), "same_zone_pairs": n_same,
                             "different_zone_pairs": n_different, "elbow_effect": dm[0] - sm[0],
                             "distance_effect": dm[1] - sm[1], "timing_effect_ms": dm[2] - sm[2]})
        total = distances.sum(axis=0)
        for start in range(0, 9999, 256):
            stop = min(start + 256, 9999)
            shuffled = rng.permuted(np.broadcast_to(zones, (stop - start, len(zones))), axis=1)
            matches = shuffled[:, left] == shuffled[:, right]
            sums = matches @ distances
            null[start:stop] += (total - sums) / n_different - sums / n_same
    if len(observed) < 2:
        return [], game_records
    observed = np.stack(observed)
    estimate = observed.mean(axis=0)
    null /= len(observed)
    pvalue = (1 + (np.abs(null) >= np.abs(estimate)).sum(axis=0)) / 10000
    draws = rng.integers(0, len(observed), size=(4000, len(observed)))
    lower, upper = np.quantile(observed[draws].mean(axis=1), [0.025, 0.975], axis=0)
    leave_one_out = (observed.sum(axis=0) - observed) / (len(observed) - 1)
    output = []
    p_adjusted = holm_adjust(pvalue)
    for j, (feature, unit) in enumerate((("elbow", "degrees"), ("wrist_pelvis_distance", "torso lengths"), ("timing", "ms"))):
        output.append({"feature": feature, "unit": unit, "games": len(observed),
                       "pitches": sum(x["pitches"] for x in game_records),
                       "same_zone_pairs": sum(x["same_zone_pairs"] for x in game_records),
                       "different_zone_pairs": sum(x["different_zone_pairs"] for x in game_records),
                       "same_zone_mean": float(np.mean(same_means, axis=0)[j]),
                       "different_zone_mean": float(np.mean(different_means, axis=0)[j]),
                       "effect_different_minus_same": estimate[j], "ci95_low": lower[j], "ci95_high": upper[j],
                       "p_permutation": pvalue[j], "p_holm_within_player_3": p_adjusted[j],
                       "positive_games": int((observed[:, j] > 0).sum()),
                       "leave_one_game_out_low": leave_one_out[:, j].min(),
                       "leave_one_game_out_high": leave_one_out[:, j].max()})
    return output, game_records


def summarize_rq2(data: dict) -> None:
    plt = setup_plots()
    rows, supports, by_game = [], [], []
    for player, item in data.items():
        meta = item["meta"]
        arrays = item["arrays"]
        columns = [0, 8]
        complete = np.isfinite(arrays["DBA"][:, :30, columns]).all(axis=(1, 2))
        complete &= np.isfinite(meta.pkh_fs_ms.to_numpy()) & meta.zone_statcast.isin([1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14]).to_numpy()
        for condition in ("primary_DBA", "FS_duration_sensitivity", "matched_Event", "matched_DBA", "matched_DBA_nosmooth"):
            mask = complete.copy()
            method = "DBA"
            if condition == "FS_duration_sensitivity":
                mask &= ~meta.fs_long_tail_flag.to_numpy(dtype=bool)
            if condition.startswith("matched_"):
                for values in arrays.values():
                    mask &= np.isfinite(values[:, :30, columns]).all(axis=(1, 2))
                method = condition.removeprefix("matched_")
            subset = meta.loc[mask].reset_index(drop=True)
            values = arrays[method][mask][:, :30, columns]
            result, games = pair_test(subset, values, 20261120)
            for row in result:
                rows.append({"player": player, "condition": condition, **row})
            for row in games:
                by_game.append({"player": player, "condition": condition, **row})
            supports.append({"player": player, "condition": condition, "complete_pitches": len(subset),
                             "available_games": subset.game_pk.nunique(), "paired_games": len(games),
                             "paired_pitches": sum(x["pitches"] for x in games)})
            print(player, condition, "complete", len(subset), "paired games", len(games), flush=True)
    result = pd.DataFrame(rows)
    primary = result.condition.eq("primary_DBA")
    result.loc[primary, "p_holm_across_players_9"] = holm_adjust(result.loc[primary, "p_permutation"].to_numpy())
    result.to_csv(OUTPUT / "tables/rq2_associations.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(supports).to_csv(OUTPUT / "tables/rq2_pair_support.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(by_game).to_csv(OUTPUT / "tables/rq2_by_game.csv", index=False, encoding="utf-8-sig")
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), layout="constrained")
    for ax, feature, title, unit in zip(axes, ("elbow", "wrist_pelvis_distance", "timing"),
                                      ("Right elbow trajectory", "Wrist–pelvis distance trajectory", "Original PKH–FS duration"),
                                      ("degrees", "torso lengths", "ms")):
        ax.axvline(0, color="#999999", linewidth=1)
        for i, player in enumerate(PLAYERS):
            row = result.loc[result.player.eq(player) & result.condition.eq("primary_DBA") & result.feature.eq(feature)].iloc[0]
            ax.plot([row.ci95_low, row.ci95_high], [i, i], color=COLORS[player], linewidth=2)
            ax.scatter(row.effect_different_minus_same, i, color=COLORS[player], s=45)
            ax.annotate(f"p={row.p_holm_within_player_3:.3f}", (row.effect_different_minus_same, i), xytext=(0, 10), textcoords="offset points", ha="center", fontsize=10)
        ax.set(yticks=range(3), yticklabels=list(PLAYERS), ylim=(-0.55, 2.7), title=title,
               xlabel=f"Different-zone minus same-zone pair gap ({unit})")
        ax.invert_yaxis()
        ax.grid(axis="x", alpha=0.13)
    fig.suptitle("Within-game pitch-location association · Training four-seam fastballs only\nPositive values mean same-zone pairs were more similar · Game bootstrap 95% intervals", fontsize=13)
    fig.supxlabel("Displayed p-values use Holm correction for the three outcomes within each pitcher; the table also reports correction across all nine tests", fontsize=10)
    fig.savefig(OUTPUT / "figures/rq2_cross_player_associations.png", dpi=170)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for ax, condition, title in zip(axes, ("primary_DBA", "FS_duration_sensitivity"),
                                    ("All paired FF training pitches", "FS–BR* ≤250 ms diagnostic subset")):
        ax.axvline(0, color="#999999")
        for i, player in enumerate(PLAYERS):
            row = result.loc[result.player.eq(player) & result.condition.eq(condition) & result.feature.eq("timing")].iloc[0]
            ax.plot([row.ci95_low, row.ci95_high], [i, i], color=COLORS[player], linewidth=2)
            ax.scatter(row.effect_different_minus_same, i, color=COLORS[player])
            ax.annotate(f"{int(row.pitches)} pitches / {int(row.games)} games", (row.effect_different_minus_same, i), xytext=(0, 11), textcoords="offset points", ha="center", fontsize=9)
        ax.set(yticks=range(3), yticklabels=list(PLAYERS), ylim=(-0.55, 2.6), title=title,
               xlabel="Different-zone minus same-zone duration gap (ms)")
        ax.invert_yaxis()
    fig.suptitle("Timing sensitivity to flagged early-foot-strike cases\nThe 250 ms subset is a diagnostic comparison; detected events remain fixed", fontsize=13)
    fig.savefig(OUTPUT / "figures/rq2_timing_sensitivity.png", dpi=170)
    plt.close(fig)
    print(result.loc[primary, ["player", "feature", "effect_different_minus_same", "ci95_low", "ci95_high", "p_holm_within_player_3", "p_holm_across_players_9"]].to_string(index=False), flush=True)


def main() -> None:
    global PROJECT, OUTPUT
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["audit", "labels", "profiles", "summarize"], default="audit")
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--player", choices=list(PLAYERS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--project-root", type=Path, default=REPO_ROOT,
                        help="Project directory containing data/preprocessed")
    parser.add_argument("--output", type=Path, required=True,
                        help="Working directory shared by audit, labels, profiles and summarize")
    args = parser.parse_args()
    PROJECT = args.project_root.resolve()
    OUTPUT = args.output.resolve()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    if args.stage == "audit":
        audit(args.fetch)
    elif args.stage == "labels":
        labels(args.fetch)
    elif args.stage == "summarize":
        data = load_profile_data()
        summarize_rq1(data)
        summarize_rq2(data)
    else:
        for player in ([args.player] if args.player else PLAYERS):
            profiles(player, args.workers)


if __name__ == "__main__":
    main()
