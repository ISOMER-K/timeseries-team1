"""T02 FS 영상 판독 결과 집계 (실행 지침 T02) — 판독이 끝난 뒤에만 구종 · 자동 결과와 합친다.

입력: fs_review_tool.html 에서 저장한 fs_video_review_result.csv (review_id, status, review_time_s, reviewer, marked_at)
      review_sample_key.csv (review_id → video_id, 구종, 단계, 자동 FS 시각 t_fs, 표본 종류)
출력: event_review.csv (투구별: 판독 frame, 자동 FS 와의 차이(30 fps frame), 판독 가능 여부, 검토자)
      event_review_summary.json · 화면 출력
판정 (실행 지침 제안 작업 기준, GT 정확도 보장 아님):
  판독 가능 사례 중 |자동 FS − 판독| ≤ 2 frame 비율 ≥ 90%, 구종 간 차이 ≤ 10%p.
  무작위 60 과 위험 표본 20 은 따로 집계하고, 위험 표본 비율을 전체 실패율로 일반화하지 않는다.
  모호 · 다른 사람 · 안 보임 은 분모에서 숨기지 않고 따로 제시.

사용법: python preprocessing/fmpt_fs_review_eval.py <result.csv> <review_sample_key.csv> <out_dir>
"""
import sys, json
from pathlib import Path
import numpy as np, pandas as pd

res, key, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
R = pd.read_csv(res); K = pd.read_csv(key)
E = K[["review_id", "video_id", "game_pk", "pitch_class", "final_stage", "fs_method", "sample", "t_fs"]].merge(R, on="review_id", how="left")
E["readable"] = E.status.eq("ok")
E["diff_frames"] = np.where(E.readable, np.round((E.t_fs - E.review_time_s) * 30), np.nan)   # + = 자동 FS 가 늦음
E["within_2"] = E.diff_frames.abs() <= 2
E.to_csv(out / "event_review.csv", index=False)
summ = {}
for s, d in E.groupby("sample"):
    r = d[d.readable]
    summ[s] = dict(n=int(len(d)), readable=int(len(r)), status_counts=d.status.fillna("not_reviewed").value_counts().to_dict(),
                   within_2_rate=float(r.within_2.mean()) if len(r) else None,
                   median_diff_frames=float(r.diff_frames.median()) if len(r) else None,
                   by_class={c: float(x.within_2.mean()) for c, x in r.groupby("pitch_class")},
                   by_fs_method={c: float(x.within_2.mean()) for c, x in r.groupby("fs_method")},
                   by_final_stage={c: float(x.within_2.mean()) for c, x in r.groupby("final_stage")})
rnd = summ.get("random", {})
cls = list((rnd.get("by_class") or {}).values())
summ["acceptance_random"] = dict(rule="within ±2 frames ≥ 90% and class gap ≤ 10%p (readable cases)",
                                 passes=bool(rnd.get("within_2_rate") is not None and rnd["within_2_rate"] >= 0.9 and len(cls) == 2 and abs(cls[0] - cls[1]) <= 0.10))
json.dump(summ, open(out / "event_review_summary.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(summ, ensure_ascii=False, indent=1))
