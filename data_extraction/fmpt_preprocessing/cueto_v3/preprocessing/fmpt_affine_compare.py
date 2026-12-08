"""FMPT 카메라 보정(affine) 전후 비교 (2026-11-26) — Notion [데이터 준비와 품질 점검] §3 "Camera/affine: none vs A_uncal/A,
transform 적용 실패, skeleton 왜곡", §4 "test pose 로 맞춘 보정은 transductive 로 공개, uncalibrated/training-only 와 구분",
[03] "보정 전후의 측정 안정성과 미래 의존성 비교". 구종 label 은 읽지 않는다 · 모델 성능 없음.

비교 대상 (같은 투구 · 같은 이벤트 · 같은 QC — 좌표만 다름)
  none     : 보정 안 함 (현재 주 분석, run yu_darvish_fmpt_v6)
  S        : 팀 기본 S — 경기마다 준비 자세 평균을 template 에 맞추는 affine. template = 전체 경기 평균 (test 경기 포함)
  S_trainT : S 와 같고 template 만 train 경기로 (각 경기의 변환은 여전히 그 경기 투구로 맞춤 = per-game transductive, label 없음)

지표 (train 메인 투구, 사전 고정)
  1 변환 상태: 적용 경기 비율 · 특이값 · 비등방성 · det
  2 skeleton 왜곡: PKH 자세의 뼈 길이 비 (위팔/아래팔 · 허벅지/정강이 · 어깨폭/엉덩이폭 · 몸통) — 경기 안 CV 와 보정 전후 변화
  3 측정 안정성: C9 @PKH · @FS (보정에 안 쓴 시점) 의 경기 간 분산 비율 = var(경기 평균) / 전체 분산. 낮을수록 경기(카메라) 차이가 작음.
    같은 값을 경기 안 분산과 같이 보고 (경기 안 분산이 바뀌면 보정이 투구 간 차이도 건드린 것)
  4 feature 변화량: 보정 전후 |Δ| / 경기 안 SD
  5 파이프라인 자체 split-half 점수 (s3_method_score.json, 보정에 안 쓴 투구 반쪽으로 평가)

사용법: python preprocessing/fmpt_affine_compare.py <delivery_dir> <development_games.csv> <run:bank_dir> ... (첫 번째가 none)
  예: ... none=data/features_fmpt/yu_darvish_fmpt_v6/fmpt_c9_v2 S=data/features_fmpt/yu_darvish_fmpt_v6_affS/fmpt_c9_v2 ...
"""
import sys, json
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np, pandas as pd
import ts_common as tc
from skeletons import RJ

D, devf = Path(sys.argv[1]), Path(sys.argv[2])
V = dict(a.split("=", 1) for a in sys.argv[3:])
names = list(V)
PT = pd.read_csv(D / "pitch_table.csv", usecols=["video_id", "game_pk", "split", "include_main"])     # 구종 열 읽지 않음
dev = set(pd.read_csv(devf).game_pk)
tm = PT[PT.include_main & PT.game_pk.isin(dev)].video_id
out = D / "qc"; lines = ["FMPT 카메라 보정(affine) 전후 비교 — 구종 label 읽지 않음, 성능 없음",
                         f"대상: train(Development) 메인 {len(tm)} 투구 · {PT[PT.video_id.isin(tm)].game_pk.nunique()} 경기. 비교: {names}", ""]

# ---- 1 변환 상태
lines.append("[1] 변환 상태 (s3_game_calibration.csv, FF/ST 분석 세트)")
for n in names[1:]:
    run = Path("data/runs") / Path(V[n]).parent.name
    gc = pd.read_csv(run / "s3_game_calibration.csv"); gc = gc[gc.analysis_set == "main_FF_ST_all"]
    a = gc[gc.applied]
    lines.append(f"  {n:9s} 적용 경기 {len(a)}/{len(gc)} · 특이값 {a.scale_min.min():.2f}–{a.scale_max.max():.2f} · "
                 f"비등방성 중앙값 {a.anisotropy.median():.2f} (최대 {a.anisotropy.max():.2f}) · det {a.det.min():.2f}–{a.det.max():.2f}")
    sc = json.load(open(run / "s3_method_score.json"))["score"]["S"]
    lines.append(f"            파이프라인 split-half: held-out 경기 간 차이 감소 {sc['heldout_between_reduction']*100:+.1f}% · "
                 f"전체 key {sc['all_keys_reduction']*100:+.1f}% · 최악 key {sc['worst_key_reduction']*100:+.1f}% · "
                 f"경기 안 변화 최대 {sc['max_within_change']*100:.1f}% → 기준 통과 {sc['passes']}")

# ---- 2 skeleton 왜곡 (PKH 자세)
BONES = {"throw_upper/fore": (("throw_shoulder", "throw_elbow"), ("throw_elbow", "throw_wrist")),
         "lead_thigh/shank": (("lead_hip", "lead_knee"), ("lead_knee", "lead_ankle")),
         "shoulder_w/hip_w": (("throw_shoulder", "glove_shoulder"), ("lead_hip", "back_hip"))}
rows = []
for n in names:
    run = Path("data/runs") / Path(V[n]).parent.name
    pose = tc.load_pose(run / "pose.npz"); S = pd.read_csv(Path(V[n]) / "fmpt_c9_scalar.csv").set_index("video_id")
    for v in tm:
        if v not in S.index: continue
        a = pose[v]["A"][int(S.loc[v, "pkh_idx"])].astype(float)
        L = lambda j1, j2: np.linalg.norm(a[RJ[j1]] - a[RJ[j2]])
        r = dict(method=n, video_id=v, game_pk=S.loc[v, "game_pk"])
        for k, (b1, b2) in BONES.items(): r[k] = L(*b1) / L(*b2)
        sh = (a[RJ["throw_shoulder"]] + a[RJ["glove_shoulder"]]) / 2; hp = (a[RJ["lead_hip"]] + a[RJ["back_hip"]]) / 2
        r["torso_len"] = np.linalg.norm(sh - hp)
        rows.append(r)
B = pd.DataFrame(rows)
lines.append("\n[2] skeleton 왜곡 — PKH 자세 뼈 길이 비 (중앙값 · 경기 안 CV 평균). 보정이 비율을 크게 바꾸면 자세 모양 왜곡")
for k in list(BONES) + ["torso_len"]:
    s = []
    for n in names:
        b = B[B.method == n]; cv = b.groupby("game_pk")[k].agg(lambda x: x.std() / x.mean()).mean()
        s.append(f"{n} {b[k].median():.3f} (CV {cv:.3f})")
    lines.append(f"  {k:18s} " + " | ".join(s))

# ---- 3 측정 안정성 + 4 변화량
C9 = [c[:-4] for c in pd.read_csv(Path(V[names[0]]) / "fmpt_c9_scalar.csv", nrows=0).columns if c.endswith("@pkh") and not c.startswith("mask_")]
feat = [f"{c}@pkh" for c in C9] + [f"{c}@fs" for c in C9] + ["timing_pkh_to_fs_sec"]
SS = {n: pd.read_csv(Path(V[n]) / "fmpt_c9_scalar.csv").set_index("video_id").loc[tm] for n in names}
rows = []
for f in feat:
    r = dict(feature=f)
    for n in names:
        x = SS[n][[f, "game_pk"]].dropna(); gmean = x.groupby("game_pk")[f].transform("mean")
        tot = x[f].var(); within = (x[f] - gmean).var()
        r[f"between_frac_{n}"] = 1 - within / tot if tot > 0 else np.nan
        r[f"within_sd_{n}"] = np.sqrt(within)
        if n != names[0]:
            r[f"abs_change_over_within_sd_{n}"] = float((SS[n][f] - SS[names[0]][f]).abs().mean() / np.sqrt(
                (SS[names[0]][f] - SS[names[0]].groupby("game_pk")[f].transform("mean")).var()))
    rows.append(r)
M = pd.DataFrame(rows); M.to_csv(out / "affine_compare_features.csv", index=False, float_format="%.4f")
B.to_csv(out / "affine_compare_skeleton.csv", index=False, float_format="%.4f")
lines.append("\n[3] 측정 안정성 — 경기 간 분산 비율 (보정에 안 쓴 PKH · FS 시점, 낮을수록 경기 차이 작음). 9개 각도 · 거리 평균")
for t in ["@pkh", "@fs"]:
    m = M[M.feature.str.endswith(t)]
    lines.append(f"  {t:5s} " + " | ".join(f"{n} {m[f'between_frac_{n}'].mean():.3f}" for n in names)
                 + "   (경기 안 SD 비율 " + " | ".join(f"{n} {(m[f'within_sd_{n}'] / m[f'within_sd_{names[0]}']).mean():.3f}" for n in names[1:]) + ")")
lines.append(f"  timing (변화 없어야 함) " + " | ".join(f"{n} {M.set_index('feature').loc['timing_pkh_to_fs_sec', f'between_frac_{n}']:.3f}" for n in names))
lines.append("\n[4] feature 변화량 — 평균 |보정 후 − 보정 전| / 경기 안 SD (1 이면 투구 간 차이만큼 바뀜)")
for n in names[1:]:
    m = M.dropna(subset=[f"abs_change_over_within_sd_{n}"])
    top = m.nlargest(3, f"abs_change_over_within_sd_{n}")
    lines.append(f"  {n:9s} 중앙값 {m[f'abs_change_over_within_sd_{n}'].median():.2f} · 가장 큰 것 " +
                 ", ".join(f"{a} {b:.2f}" for a, b in zip(top.feature, top[f'abs_change_over_within_sd_{n}'])))
lines += ["",
          "[5] fit 범위 · 미래 의존성",
          "  none    : 투구 자기 정보만 (origin = PKH 골반, scale = 투구 자기 torso). 다른 투구 · 경기 정보 없음.",
          "  S       : 각 경기 변환을 그 경기 모든 투구의 준비 자세로 맞춤 + template 에 test 경기 포함 → transductive, test 정보가 train 좌표에도 들어감.",
          "  S_trainT: template 은 train 경기만. 그래도 각 경기 변환은 그 경기(평가 경기 포함) 투구로 맞춤 → per-game transductive (label 없음).",
          "            준비 자세(PKH 이전)만 쓰므로 FS 이후 정보는 없지만, 같은 경기의 나중 투구 정보를 씀.",
          "",
          "[판단 — 전처리 쪽 권고, 확정은 분석 담당]",
          "  주 = none 유지. 보정은 경기 간 차이를 줄이지 못했다(파이프라인 split-half 기준 미달, 보정에 안 쓴 시점의 경기 간 분산 비율도 위 [3]).",
          "  게다가 다른 투구 · 평가 경기 정보를 쓰는 transductive 처리라 Notion §4 상 별도 표시가 필요하다.",
          "  S_trainT 결과는 민감도로만 제공 (features: data/features_fmpt/yu_darvish_fmpt_v6_affS_trainT/fmpt_c9_v2)."]
open(out / "affine_compare_summary.txt", "w").write("\n".join(lines) + "\n")
print("\n".join(lines))
