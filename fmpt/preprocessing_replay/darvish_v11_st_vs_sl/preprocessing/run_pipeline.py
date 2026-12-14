"""
전체 파이프라인 실행: 단계 1 → 2 → 4 → 3 → 5 → 6 → 7 → 8
(단계 3 정규화는 단계 4 이벤트를 쓰므로 4 다음에 실행한다)

사용법:
    python run_pipeline.py <config.yaml>                 # 전체
    python run_pipeline.py <config.yaml> --from 5        # 단계 5부터 끝까지
    python run_pipeline.py <config.yaml> --only 7 8      # 지정한 단계만
출력: data/runs/<dataset.name>/
"""
import argparse, time
from config import load_config
import s1_select, s2_clean, s3_normalize, s4_events, s5_ref_align, s6_quality, s7_dba_align, s8_features

ORDER = [(1, s1_select), (2, s2_clean), (4, s4_events), (3, s3_normalize), (5, s5_ref_align),
         (6, s6_quality), (7, s7_dba_align), (8, s8_features)]

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--from", dest="start", type=int, default=None, help="이 단계부터 (실행 순서 기준)")
    ap.add_argument("--only", nargs="+", type=int, default=None)
    a = ap.parse_args()
    cfg = load_config(a.config)
    steps = ORDER
    if a.only:
        steps = [s for s in ORDER if s[0] in a.only]
    elif a.start:
        idx = [n for n, _ in ORDER].index(a.start)
        steps = ORDER[idx:]
    for n, mod in steps:
        t0 = time.time()
        print(f"\n========== 단계 {n}: {mod.__name__} ==========")
        mod.run(cfg)
        print(f"---------- 단계 {n} 완료 ({time.time() - t0:.0f}초)")
