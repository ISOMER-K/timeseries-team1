"""실행 지침 (FMPT_agent_execution_plan_20261122) T01 · T04 대응 — 전달 묶음을 다시 만들기 전 단계 (2026-11-26 저녁)

1. 구종 conflict (T01 3번: 원본 code 와 공식 pitch type 이 충돌하면 양쪽 보존 · 격리)
   PickleBot 원천 구종 vs MLB statsapi feed/live 공식 구종 (play_id 정확 일치). FF→FF, ST→ST 가 아니면 conflict.
2. coverage 규칙 (T04 · §3 처리 범위 4번: "gap ≤ 2 frame, feature 별 유효 phase ≥ 80% 제안 — train 품질 분포에서 잠금")
   각 투구 · C9 feature 별로 PKH→FS 구간의 최대 연속 (보간 또는 결측) frame 수와 32점 궤적 유효 비율을 계산.
   규칙은 실행 지침 제안값 그대로 쓰고, train(Development) 메인 분포로 확인만 한다 (구종 label 안 읽음).
출력 (data/qc/contract_v6/): label_conflicts.csv, coverage_by_pitch.csv, coverage_rule_locked.json, extra_exclusions.csv

사용법: python preprocessing/fmpt_plan_contract_prep.py <delivery_dir(현재)> <development_games.csv> <statsapi_feed.csv> <out_dir>
"""
import sys, json, hashlib
from pathlib import Path
import numpy as np, pandas as pd

D, devf, feedf, out = map(Path, sys.argv[1:5]); out.mkdir(parents=True, exist_ok=True)
GAP_MAX, VALID_MIN = 2, 0.80
sha = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()

PT = pd.read_csv(D / "pitch_table.csv")
F = pd.read_csv(feedf)
m = PT[["video_id", "play_id", "game_pk", "pitch_type_raw"]].merge(F[["play_id", "game_pk", "pitch_type_statsapi", "pitch_desc_statsapi"]],
                                                                  on="play_id", how="left", suffixes=("", "_api"))
m["label_status"] = np.where(m.pitch_type_statsapi.isna(), "statsapi_missing",
                             np.where(m.pitch_type_raw == m.pitch_type_statsapi, "ok", "conflict"))
LC = m[m.label_status != "ok"].copy()
LC.to_csv(out / "label_conflicts.csv", index=False)
print(f"[label] statsapi 일치 {int((m.label_status == 'ok').sum())}/{len(m)} · conflict {int((m.label_status == 'conflict').sum())} · 없음 {int((m.label_status == 'statsapi_missing').sum())}")

FW = np.load(D / "features/fmpt_c9_framewise.npz"); SH = np.load(D / "features/fmpt_c9_shape.npz")
off, I, V, vids = FW["offset"], FW["interp"], FW["valid"], FW["video_id"]
names = list(FW["feature_names"]); si = {v: i for i, v in enumerate(SH["video_id"])}
rows = []
for k, v in enumerate(vids):
    bad = I[off[k]:off[k + 1]] | ~V[off[k]:off[k + 1]]
    r = dict(video_id=v)
    for f, n in enumerate(names):
        run = mx = 0
        for b in bad[:, f]:
            run = run + 1 if b else 0; mx = max(mx, run)
        r[f"maxgap_{n}"] = mx
        r[f"validphase_{n}"] = float(SH["valid"][si[v], :, f].mean())
    rows.append(r)
C = pd.DataFrame(rows)
C["max_gap_frames"] = C[[c for c in C if c.startswith("maxgap_")]].max(axis=1)
C["min_valid_phase"] = C[[c for c in C if c.startswith("validphase_")]].min(axis=1)
C["coverage_ok"] = (C.max_gap_frames <= GAP_MAX) & (C.min_valid_phase >= VALID_MIN)
C.to_csv(out / "coverage_by_pitch.csv", index=False, float_format="%.4f")
dev = set(pd.read_csv(devf).game_pk)
T = C.merge(PT[["video_id", "game_pk", "include_main"]], on="video_id")
t = T[T.game_pk.isin(dev) & T.include_main]
lock = dict(rule=f"max consecutive (interpolated or missing) frames ≤ {GAP_MAX} on the 30 fps PKH→FS axis AND per-feature valid 32-phase fraction ≥ {VALID_MIN} — for all 9 C9 features",
            source="FMPT_agent_execution_plan_20261122 §3 처리 범위 4번 제안값 (그대로 채택)",
            train_check=dict(n=int(len(t)), gap_distribution={int(k): int(v) for k, v in t.max_gap_frames.value_counts().sort_index().items()},
                             share_gap_le_2=float((t.max_gap_frames <= GAP_MAX).mean()), min_valid_phase_min=float(t.min_valid_phase.min()),
                             pass_rate=float(t.coverage_ok.mean())),
            scope="train(Development) include_main (v6 기준), pitch class not read", dev_sha256=sha(devf))
json.dump(lock, open(out / "coverage_rule_locked.json", "w"), ensure_ascii=False, indent=1)
print(f"[coverage] 전체 bank 실패 {int((~C.coverage_ok).sum())} · train 메인 통과율 {lock['train_check']['pass_rate']:.3f}")

X = pd.concat([
    LC[LC.label_status == "conflict"].assign(stage="label_conflict",
        detail=lambda d: "PickleBot " + d.pitch_type_raw + " vs statsapi " + d.pitch_type_statsapi + " (" + d.pitch_desc_statsapi + ")")[["video_id", "stage", "detail"]],
    C[~C.coverage_ok].assign(stage="coverage_fail",
        detail=lambda d: "max gap " + d.max_gap_frames.astype(str) + " frames, min valid phase " + d.min_valid_phase.round(3).astype(str))[["video_id", "stage", "detail"]],
]).drop_duplicates("video_id", keep="first")
X.to_csv(out / "extra_exclusions.csv", index=False)
print(f"[extra] {X.stage.value_counts().to_dict()}")
