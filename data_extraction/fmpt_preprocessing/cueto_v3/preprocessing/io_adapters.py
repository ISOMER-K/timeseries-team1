"""
입력 adapter: 어떤 형식의 manifest·keypoint 파일이 들어와도 같은 내부 형식(canonical clip)으로 바꾼다.

canonical clip (dict)
  kp     (T, 12, 2) float64  role 순서 12관절 좌표, 픽셀 단위, y 아래쪽 + (이미지 좌표)
  sc     (T, 12)    float64  keypoint score (없으면 score_missing_value)
  t      (T,)       float64  초 (원본 시간축)
  fi     (T,)       int64    원본 프레임 번호
  box    (T, 4)     float64  투수 박스 x1 y1 x2 y2 (없으면 keypoint 로 만든 박스)
  cut    (T,)       float64  scene cut score (없으면 0)
  fps    float               timestamps 로 계산한 원본 fps
  box_from_keypoints bool    박스를 keypoint 로 만들었는지

지원 형식: npz / csv (wide·long 자동 판별) / json / custom("module:function")
keypoint 형식: skeletons.FORMATS 의 이름 또는 custom (joint_index_override)
"""
import importlib, json, re
import numpy as np, pandas as pd
from config import resolve
import skeletons as sk

STD_COLS = ["video_id", "pitch_uid", "file", "pitcher_id", "throws", "pitch_type", "game_id", "group_source", "date", "season",
            "fps_manifest", "image_width", "image_height"]


# ---------------------------------------------------------------- manifest
def load_manifest(cfg):
    """manifest CSV → 표준 열이 추가된 DataFrame (원본 열도 그대로 유지: stage1 query 에서 쓸 수 있음)"""
    d = cfg["dataset"]; mc = d["manifest_columns"]
    m = pd.read_csv(resolve(d["manifest"]))
    get = lambda key: m[mc[key]] if mc.get(key) and mc[key] in m.columns else None
    out = m.copy()
    for key in ("video_id", "file"):
        if get(key) is None:
            raise ValueError(f"manifest 에 필수 열 '{mc.get(key)}' ({key}) 가 없다")
    out["video_id"] = get("video_id").astype(str)
    out["file"] = get("file")
    pid = get("pitcher_id")
    out["pitcher_id"] = pid.astype(str) if pid is not None else d["default_pitcher_id"]
    thr = get("throws")
    if thr is not None:
        out["throws"] = thr.astype(str).str.upper().str[0]
    else:
        rx = re.compile(d["throws_regex"]) if d.get("throws_regex") else None
        def parse(s):
            mm = rx.search(str(s)) if rx else None
            return mm.group(1).upper() if mm else d["default_throws"]
        out["throws"] = out["pitcher_id"].map(parse)
    bad = ~out.throws.isin(["R", "L"])
    if bad.any():
        raise ValueError(f"throws 가 R/L 이 아닌 행이 있다: {out.loc[bad, 'throws'].unique()[:5]}")
    for key, col in (("pitch_type", "pitch_type"), ("date", "date"), ("season", "season")):
        v = get(key)
        out[col] = v if v is not None else np.nan
    g = get("game_id")
    out["game_id"] = g.astype(str) if g is not None else (out["date"].astype(str) if get("date") is not None else "game0")
    # game 구분의 출처: game_id 열을 썼으면 그 열 이름(예: game_pk), 날짜로 대신했으면 date_proxy
    out["group_source"] = (mc["game_id"] if g is not None else ("date_proxy" if get("date") is not None else "single_game"))
    # 투구 ID: 한 투구에 영상이 여러 개일 수 있는 자료에서 집계·split 단위 (없으면 video_id 로 대신)
    u = get("pitch_uid")
    out["pitch_uid"] = u.astype(str) if u is not None else out["video_id"]
    v = get("fps"); out["fps_manifest"] = v if v is not None else np.nan
    v = get("image_width"); out["image_width"] = v.fillna(d["image_width_default"]) if v is not None else d["image_width_default"]
    v = get("image_height"); out["image_height"] = v.fillna(d["image_height_default"]) if v is not None else d["image_height_default"]
    if out.video_id.duplicated().any():
        raise ValueError("manifest 에 중복 video_id 가 있다")
    return out


# ---------------------------------------------------------------- 형식별 reader → (kp_K, sc_K, t, fi, box, cut)
def _read_npz(path, cfg):
    f = cfg["dataset"]["npz_fields"]
    z = np.load(path, allow_pickle=False)
    g = lambda k: z[f[k]] if f.get(k) and f[k] in z.files else None
    kp = g("keypoints")
    if kp is None:
        raise ValueError(f"{path}: keypoints 배열 '{f.get('keypoints')}' 없음")
    return kp, g("scores"), g("timestamps"), g("frame_indices"), g("boxes"), g("scene_cut")


def _read_csv(path, cfg):
    c = cfg["dataset"]["csv"]
    names = sk.FORMATS.get(cfg["dataset"]["keypoint_format"])
    df = pd.read_csv(path)
    if c["long_joint_col"] in df.columns:                       # long: frame, joint, x, y, score
        frames_ = np.sort(df[c["frame_col"]].unique())
        jcol = df[c["long_joint_col"]]
        if not pd.api.types.is_numeric_dtype(jcol):          # 관절 이름 (문자열)
            if names is None:
                raise ValueError("long CSV 의 joint 가 이름이면 keypoint_format 이 이름 목록을 가져야 한다")
            jidx = jcol.map({n: i for i, n in enumerate(names)})
        else:
            jidx = jcol.astype(int)
        K = int(jidx.max()) + 1 if names is None else len(names)
        fpos = pd.Series(np.arange(len(frames_)), index=frames_)[df[c["frame_col"]]].to_numpy()
        kp = np.full((len(frames_), K, 2), np.nan); sc = None
        kp[fpos, jidx.to_numpy(), 0] = df[c["long_x_col"]].to_numpy()
        kp[fpos, jidx.to_numpy(), 1] = df[c["long_y_col"]].to_numpy()
        if c["long_score_col"] in df.columns:
            sc = np.full((len(frames_), K), np.nan); sc[fpos, jidx.to_numpy()] = df[c["long_score_col"]].to_numpy()
        per_frame = df.groupby(c["frame_col"]).first().loc[frames_]
    else:                                                        # wide: 프레임당 1행
        pat = c["wide_pattern"]
        if names is None:
            names = [f"kp{i}" for i in range(10000) if pat.format(name=f"kp{i}", axis="x") in df.columns]
        kp = np.stack([np.stack([df[pat.format(name=n, axis=a)].to_numpy(float) if pat.format(name=n, axis=a) in df.columns
                                 else np.full(len(df), np.nan) for a in "xy"], -1) for n in names], 1)
        sc_cols = [pat.format(name=n, axis="score") for n in names]
        sc = np.stack([df[s].to_numpy(float) if s in df.columns else np.full(len(df), np.nan) for s in sc_cols], 1) \
            if any(s in df.columns for s in sc_cols) else None
        frames_ = df[c["frame_col"]].to_numpy() if c["frame_col"] in df.columns else np.arange(len(df))
        per_frame = df
    t = per_frame[c["time_col"]].to_numpy(float) if c["time_col"] in per_frame.columns else None
    box = per_frame[c["box_cols"]].to_numpy(float) if all(b in per_frame.columns for b in c["box_cols"]) else None
    cut = per_frame[c["scene_cut_col"]].to_numpy(float) if c["scene_cut_col"] in per_frame.columns else None
    return kp, sc, t, np.asarray(frames_), box, cut


def _read_json(path, cfg):
    """{"frames": [{"frame": i, "time": t, "keypoints": [[x, y, score], ...], "box": [x1,y1,x2,y2], "scene_cut": s}, ...]}
    또는 frames 리스트 자체."""
    obj = json.loads(open(path, encoding="utf-8").read())
    fr = obj["frames"] if isinstance(obj, dict) else obj
    kps = np.array([f["keypoints"] for f in fr], float)
    kp = kps[..., :2]; sc = kps[..., 2] if kps.shape[-1] > 2 else None
    t = np.array([f["time"] for f in fr], float) if all("time" in f for f in fr) else None
    fi = np.array([f.get("frame", i) for i, f in enumerate(fr)])
    box = np.array([f["box"] for f in fr], float) if all("box" in f for f in fr) else None
    cut = np.array([f.get("scene_cut", 0.0) for f in fr], float) if any("scene_cut" in f for f in fr) else None
    return kp, sc, t, fi, box, cut


def _read_custom(path, cfg):
    mod, fn = cfg["dataset"]["custom_reader"].split(":")
    d = getattr(importlib.import_module(mod), fn)(path, cfg)
    return d["keypoints"], d.get("scores"), d.get("timestamps"), d.get("frame_indices"), d.get("boxes"), d.get("scene_cut")


READERS = {"npz": _read_npz, "csv": _read_csv, "json": _read_json, "custom": _read_custom}


# ---------------------------------------------------------------- 공통 변환
def read_clip(cfg, row):
    """manifest 표준 행 1개 → canonical clip dict"""
    d = cfg["dataset"]
    path = resolve(d["raw_dir"]) / str(row["file"])
    kp, sc, t, fi, box, cut = READERS[d["file_format"]](path, cfg)
    kp = np.asarray(kp, float)
    T = len(kp)
    W, H = float(row["image_width"]), float(row["image_height"])
    if d["coord_units"] == "normalized":
        kp = kp * np.array([W, H])
        if box is not None:
            box = np.asarray(box, float) * np.array([W, H, W, H])
    if d["y_axis"] == "up":
        kp[..., 1] = H - kp[..., 1]
        if box is not None:
            box = np.asarray(box, float).copy(); box[:, [1, 3]] = H - box[:, [3, 1]]
    sc = np.full(kp.shape[:2], float(d["score_missing_value"])) if sc is None else np.asarray(sc, float)
    fi = np.arange(T) if fi is None else np.asarray(fi).astype(np.int64)
    if t is None:
        fps_m = row.get("fps_manifest")
        if fps_m is None or not np.isfinite(fps_m):
            raise ValueError(f"{row['video_id']}: timestamps 도 manifest fps 도 없다")
        t = fi / float(fps_m)
    t = np.asarray(t, float)
    box_from_kp = box is None
    if box_from_kp:                                    # keypoint 로 박스 만들기 (score ≥ conf_thr 관절만)
        ok = (sc >= cfg["stage2"]["conf_thr"])[..., None] & np.isfinite(kp)
        xs = np.where(ok[..., 0], kp[..., 0], np.nan); ys = np.where(ok[..., 1], kp[..., 1], np.nan)
        with np.errstate(all="ignore"):
            box = np.stack([np.nanmin(xs, 1), np.nanmin(ys, 1), np.nanmax(xs, 1), np.nanmax(ys, 1)], 1)
    cut = np.zeros(T) if cut is None else np.asarray(cut, float)
    kp12 = sk.to_roles(kp, d["keypoint_format"], row["throws"], d.get("joint_index_override"))
    sc12 = sk.to_roles(sc, d["keypoint_format"], row["throws"], d.get("joint_index_override"))
    dt = np.diff(t)
    fps = float(1 / np.median(dt[dt > 0])) if (dt > 0).any() else float(row.get("fps_manifest", np.nan))
    return dict(kp=kp12, sc=sc12, t=t, fi=fi, box=np.asarray(box, float), cut=cut, fps=fps,
                box_from_keypoints=box_from_kp)
