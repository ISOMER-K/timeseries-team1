# Pitcher Selector v2 Benchmark

- Offline trace/QC pass: 20 videos in 30.937 seconds.
- This timing covers NPZ reading, deterministic track association, and derived artifact writes only.
- Historical legacy median: 192.017 s; optimized median: 186.016 s; optimized throughput change: 3.23%. These were prior full GPU extraction runs, not a selector v2 comparison.
- RT-DETR and ViTPose were not run in this environment; new GPU FPS/utilization and end-to-end v2 comparison remain unmeasured.
