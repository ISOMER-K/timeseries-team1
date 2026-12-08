"""
FMPT T02: FS 조기 검출 제외 기준을 학습 경기만으로 정하고 고정(lock) + 분석용 포함 flag 만들기

원칙
  - 학습 경기만 본다 (split 담당이 준 training 목록). 검증 · test 경기는 기준 계산에 안 들어간다.
  - 구종(label)을 보지 않고 FF+ST 를 합친 분포로 정한다. 구종별 비율은 '보고'만 한다.
  - 모델 성능을 보기 전에 실행한다. 한 번 만든 lock 파일은 덮어쓰지 않는다 (--force 없이는 거부).
  - BR 실패 구제 투구(qc_rescued_br_fail)는 FS→BR* 간격을 믿을 수 없어 기준 계산에서 뺀다.

기준 (--method, 사전에 정한 두 가지 중 하나)
  fixed   d_fs_br_ms > --fixed-ms (기본 250, 11/24 임시 기준과 같음)
  robust  d_fs_br_ms > 학습 경기 중앙값 + k × 1.4826 × MAD (기본 k = 3)
  아래쪽 기준 (FS 가 늦게 잡힌 경우, 11/25 결정: 근거 확인 후에만 켠다)
    --lower-ms X        d_fs_br_ms < X 도 제외 (fixed · robust 공통, 지정 시 우선)
    --two-sided         robust 에서 중앙값 − k × robust SD 미만도 제외
  FS→BR* 간격이 없으면(NaN) fs_unverifiable → 메인 제외
  B1′ (11/26 결정): --max-ankle-height H  FS 시점 앞발목 높이(qc_fs_ankle_height, 착지 위치 대비 몸통 길이) ≥ H 이면 제외 (fs_ankle_high)
    H 는 train 경기 기본 규칙(ankle_plant) FS 높이의 99% 분위수가 H 보다 작은지 확인하고 lock 에 함께 기록

입력
  --bank   fmpt_feature_bank.py 결과 fmpt_c9_scalar.csv
  --train  학습 경기 목록 CSV (game_pk 또는 game_id 열, 없으면 video_id 열)
출력 (--out, 기본 = bank 폴더)
  fs_rule_locked.json          기준 · 파라미터 · 학습 목록 sha256 · 학습 수량 · 만든 시각
  fmpt_c9_analysis_flags.csv   모든 bank 투구의 flag 와 분석 세트별 포함 여부
  fs_rule_report.txt           학습 경기 분포 + class × fps 제외 비율 (QC 보고, 성능 아님)

분석 세트 (열)
  include_main           FS 조기 아님 & 구제 투구 아님 & key pose NaN 없음          ← 메인
  include_sens_all       key pose NaN 없음 (FS 조기 · 구제 포함 전부)                ← 민감도: 제외 안 했을 때
  include_sens_causal    include_main & s2 가 FS 이후 frame 안 씀 (qc_upstream_post_fs)  ← 민감도: 엄격한 인과성
  include_sens_plant     include_main & FS 를 기본 규칙(ankle_plant)으로 찾음            ← 민감도: FS 검출 방식 (11/25 결정,
                         예전 'FS 기준 엄격' run 대신 — 그 run 은 보조 규칙 비율만 늘려 비교가 안 됐음)
  include_sens_rescued   include_main 에 BR 실패 구제 투구(FS 기준 통과분) 추가         ← 민감도: BR 구제
  include_sens_no_height include_main 에서 B1′ 발목 높이 기준만 뺀 것 (= B1′ 이전 메인)   ← 민감도: B1′ 영향

사용법
  python preprocessing/fmpt_fs_rule.py --bank data/features_fmpt/yu_darvish_fmpt_v1/fmpt_c9_v1/fmpt_c9_scalar.csv \
         --train data/split/train_games.csv [--method fixed|robust] [--fixed-ms 250] [--k 3] [--out DIR] [--force]
"""
import argparse, hashlib, json, sys
from datetime import datetime, timezone
from pathlib import Path
import numpy as np, pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bank", required=True)
    ap.add_argument("--train", required=True)
    ap.add_argument("--method", default="fixed", choices=["fixed", "robust"])
    ap.add_argument("--fixed-ms", type=float, default=250.0)
    ap.add_argument("--k", type=float, default=3.0)
    ap.add_argument("--lower-ms", type=float, default=None, help="이 값 미만도 제외 (FS 늦게 잡힘). fixed · robust 공통")
    ap.add_argument("--two-sided", action="store_true", help="robust: 아래쪽도 제외")
    ap.add_argument("--max-ankle-height", type=float, default=None, help="B1′: FS 시점 발목 높이 ≥ 이 값이면 제외")
    ap.add_argument("--out", default=None)
    ap.add_argument("--force", action="store_true", help="기존 lock 덮어쓰기 (기록이 남도록 이유를 문서에 적을 것)")
    a = ap.parse_args()

    bank = Path(a.bank); out = Path(a.out) if a.out else bank.parent; out.mkdir(parents=True, exist_ok=True)
    lock = out / "fs_rule_locked.json"
    if lock.exists() and not a.force:
        sys.exit(f"[중단] {lock} 가 이미 있다 (기준 고정됨). 바꾸려면 --force + 결정 기록")
    S = pd.read_csv(bank, low_memory=False).copy()
    tr = pd.read_csv(a.train)
    key = next((c for c in ["game_pk", "game_id", "video_id"] if c in tr and c in S), None)
    if key is None:
        sys.exit("[중단] train 목록과 bank 에 공통 열(game_pk / game_id / video_id)이 없다")
    log = []; say = lambda *x: (print(*x), log.append(" ".join(str(y) for y in x)))
    if key == "game_id" and "group_source" in S and (S.group_source == "date_proxy").any():
        say("[주의] game_id 가 date proxy — 검증된 game_pk 전까지 이 lock 은 임시(provisional)로만 취급")
    S["is_train"] = S[key].astype(str).isin(tr[key].astype(str))
    rescued = S.get("qc_rescued_br_fail", pd.Series(False, index=S.index)).fillna(False).astype(bool)
    fit = S[S.is_train & ~rescued & S.d_fs_br_ms.notna()]
    if len(fit) < 30:
        sys.exit(f"[중단] 기준 계산에 쓸 학습 투구가 {len(fit)}개뿐")
    x = fit.d_fs_br_ms.to_numpy(float)
    med = float(np.median(x)); rsd = float(1.4826 * np.median(np.abs(x - med)))
    thr = a.fixed_ms if a.method == "fixed" else med + a.k * rsd
    # 아래쪽: --lower-ms 가 있으면 그 값 (fixed · robust 공통), 없으면 robust --two-sided 일 때 중앙값 − k·robust SD
    # (2026-11-26: 분포가 오른쪽으로 길어 대칭 robust 아래쪽이 −15 ms 로 효과 없음 → 눈 확인 근거로 60 ms 고정, docs 참조)
    lo = a.lower_ms if a.lower_ms is not None else (med - a.k * rsd if (a.method == "robust" and a.two_sided) else None)
    lo = lo if lo is not None else -np.inf

    fps = np.where(S.fps_native > 45, "60fps", "30fps") if "fps_native" in S else "all"
    F = S[["video_id"] + [c for c in ["game_pk", "game_id", "group_source", "pitch_class", "pitch_type_raw", "season"] if c in S]].copy()
    F["fps_class"] = fps; F["is_train"] = S.is_train
    F["d_fs_br_ms"] = S.d_fs_br_ms
    F["fs_unverifiable"] = S.d_fs_br_ms.isna()
    F["fs_early"] = (S.d_fs_br_ms > thr) | F.fs_unverifiable
    F["fs_late"] = S.d_fs_br_ms < lo
    F["fs_method"] = S.get("fs_method", pd.Series(np.nan, index=S.index))
    hh = S.get("qc_fs_ankle_height", pd.Series(np.nan, index=S.index))
    F["fs_ankle_height"] = hh
    F["fs_ankle_high"] = (hh >= a.max_ankle_height) | hh.isna() if a.max_ankle_height is not None else False
    hinfo = None
    if a.max_ankle_height is not None:
        ref = S[S.is_train & S.fs_method.eq("ankle_plant")].qc_fs_ankle_height.dropna()
        hinfo = dict(max_ankle_height=a.max_ankle_height, train_plant_n=int(len(ref)),
                     train_plant_p99=round(float(ref.quantile(.99)), 4), train_plant_max=round(float(ref.max()), 4),
                     check="train ankle_plant FS p99 < max_ankle_height", check_passed=bool(ref.quantile(.99) < a.max_ankle_height),
                     n_missing_height=int(hh.isna().sum()))
        if not hinfo["check_passed"]:
            sys.exit(f"[중단] train 기본 규칙 FS 높이 99% 분위수 {hinfo['train_plant_p99']} ≥ {a.max_ankle_height}")
    F["rescued_br_fail"] = rescued
    F["upstream_post_fs"] = S.qc_upstream_post_fs.astype(bool)
    F["kp_nan"] = S.qc_any_nan_kp.astype(bool)
    F["include_sens_no_height"] = ~F.fs_early & ~F.fs_late & ~F.rescued_br_fail & ~F.kp_nan
    F["include_main"] = F.include_sens_no_height & ~F.fs_ankle_high
    F["include_sens_all"] = ~F.kp_nan
    F["include_sens_causal"] = F.include_main & ~F.upstream_post_fs
    F["include_sens_plant"] = F.include_main & F.fs_method.eq("ankle_plant")
    F["include_sens_rescued"] = ~F.fs_early & ~F.fs_late & ~F.kp_nan & ~F.fs_ankle_high
    F["fs_rule"] = f"{a.method}:({'' if not np.isfinite(lo) else f'{lo:.1f}'}, {thr:.1f}] ms"
    F.to_csv(out / "fmpt_c9_analysis_flags.csv", index=False)

    rec = dict(rule="exclude if d_fs_br_ms > threshold_ms, < lower_ms (if set), or missing", method=a.method,
               threshold_ms=round(thr, 3), lower_ms=(round(lo, 3) if np.isfinite(lo) else None),
               params=dict(fixed_ms=a.fixed_ms, k=a.k, lower_ms_arg=a.lower_ms, two_sided=a.two_sided), fit_scope="training games only, pooled over classes (label-independent), "
               "rescued_br_fail excluded from fit", train_key=key, train_file=str(a.train),
               train_file_sha256=hashlib.sha256(Path(a.train).read_bytes()).hexdigest(),
               n_fit_pitches=int(len(fit)), n_fit_games=int(fit[key].nunique()) if key != "video_id" else None,
               train_median_ms=round(med, 2), train_robust_sd_ms=round(rsd, 2), bank_file=str(bank),
               created_utc=datetime.now(timezone.utc).isoformat(timespec="seconds"), ankle_height_rule=hinfo,
               note="QC rule fixed before any model performance is seen")
    lock.write_text(json.dumps(rec, indent=2, ensure_ascii=False), encoding="utf-8")

    T = F[F.is_train]
    say(f"FS 기준 고정: {a.method} → 유지 구간 d_fs_br_ms ∈ [{lo:.1f}, {thr:.1f}] ms (학습 투구 {len(fit)}, 중앙값 {med:.1f}, robust SD {rsd:.1f})")
    say("[학습 경기 d_fs_br_ms 분위수]\n" + pd.Series(x).quantile([.05, .25, .5, .75, .9, .95, .99]).round(1).to_string())
    if "pitch_class" in T:
        g = T.groupby(["pitch_class", "fps_class"])
        say("[학습 경기: class × fps 제외 비율 — QC 보고]\n" + pd.DataFrame({
            "n": g.size(), "fs_early_rate": g.fs_early.mean().round(3), "fs_late_rate": g.fs_late.mean().round(3),
            "rescued_rate": g.rescued_br_fail.mean().round(3), "ankle_high_rate": g.fs_ankle_high.mean().round(3),
            "include_main_n": g.include_main.sum()}).to_string())
        r = T.groupby("pitch_class").fs_early.mean()
        if len(r) == 2:
            say(f"[학습 경기] FS 조기 비율 차이 (class 간) = {abs(r.iloc[0] - r.iloc[1]):.3f} → 0.05 이상이면 보고서에 confound 주의 문구")
            r2 = T.groupby("pitch_class").include_main.mean()
            say(f"[학습 경기] 메인 유지 비율 차이 (class 간) = {abs(r2.iloc[0] - r2.iloc[1]):.3f} ({r2.round(3).to_dict()})")
    sets = ["include_main", "include_sens_all", "include_sens_causal", "include_sens_plant", "include_sens_rescued", "include_sens_no_height"]
    if "pitch_class" in F:
        say("[전체 bank] 분석 세트 수량 (class 별)\n" + F.groupby("pitch_class")[sets].sum().T.to_string())
    else:
        say("[전체 bank] 분석 세트 수량\n" + F[sets].sum().to_string())
    (out / "fs_rule_report.txt").write_text("\n".join(log) + "\n", encoding="utf-8")
    say(f"저장: {lock.name}, fmpt_c9_analysis_flags.csv, fs_rule_report.txt → {out}")


if __name__ == "__main__":
    main()
