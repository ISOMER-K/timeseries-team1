## V0 data check
[ff_st] subset=include_main
pitch_class   FF   SL
split                
test         136   96
train        666  378
validation   148  104
[ff_sl] subset=include_main_same_season
pitch_class   FF   SL
split                
test          76   59
train        260  307
validation    73   82
                                            0                         1
comp                                    ff_st                     ff_sl
subset                           include_main  include_main_same_season
n                                        1528                       857
games_train                               112                        75
games_validation                           24                        17
games_test                                 25                        17
overlap_train&validation                    0                         0
overlap_train&test                          0                         0
overlap_validation&test                     0                         0
prior_fml_test_games_in_sample              0                         0
context_missing_rows                        0                         0
A8_row_order_matches_C9                  True                      True
forbidden_cols_in_matrices                  0                         0
FF_identical_across_comparisons          True                      True
V0 pass: True

## V1 C tuning (train games only, StratifiedGroupKFold 5)
ff_st C9 B1     C=0.001 cv_auc=0.529
ff_st C9 P1     C=10 cv_auc=0.510
ff_st C9 P2     C=100 cv_auc=0.648
ff_st C9 P3     C=0.1 cv_auc=0.809
ff_st C9 P4     C=0.1 cv_auc=0.811
ff_st C9 P4+B1  C=0.1 cv_auc=0.803
ff_st A8 P1     C=0.3162 cv_auc=0.608
ff_st A8 P2     C=10 cv_auc=0.681
ff_st A8 P3     C=0.1 cv_auc=0.823
ff_st A8 P4     C=0.1 cv_auc=0.823
ff_st A8 P4+B1  C=0.1 cv_auc=0.821
ff_sl C9 B1     C=31.62 cv_auc=0.683
ff_sl C9 P1     C=0.1 cv_auc=0.636
ff_sl C9 P2     C=0.1 cv_auc=0.706
ff_sl C9 P3     C=0.1 cv_auc=0.813
ff_sl C9 P4     C=0.1 cv_auc=0.813
ff_sl C9 P4+B1  C=0.03162 cv_auc=0.831
ff_sl A8 P1     C=0.001 cv_auc=0.618
ff_sl A8 P2     C=100 cv_auc=0.719
ff_sl A8 P3     C=0.1 cv_auc=0.802
ff_sl A8 P4     C=0.1 cv_auc=0.802
ff_sl A8 P4+B1  C=0.03162 cv_auc=0.816

## V2 ladder preview (train -> val)
     comp bank   rung    auc     ba  f1_macro  logloss    n  n_pos  auc_lo  auc_hi
0   ff_st   C9     B0  0.500  0.500     0.370    0.683  252    104   0.500   0.500
1   ff_st   C9     B1  0.496  0.505     0.505    0.692  252    104   0.411   0.591
2   ff_st   C9     P1  0.573  0.547     0.538    0.685  252    104   0.503   0.646
3   ff_st   C9     P2  0.737  0.687     0.680    0.657  252    104   0.655   0.808
4   ff_st   C9     P3  0.779  0.705     0.696    0.647  252    104   0.667   0.873
5   ff_st   C9     P4  0.778  0.720     0.712    0.654  252    104   0.669   0.872
6   ff_st   C9  P4+B1  0.788  0.709     0.700    0.645  252    104   0.678   0.884
7   ff_st   A8     P4  0.818  0.753     0.749    0.561  252    104     NaN     NaN
8   ff_sl   C9     B0  0.500  0.500     0.346    0.692  155     82   0.500   0.500
9   ff_sl   C9     B1  0.648  0.596     0.593    0.670  155     82   0.561   0.736
10  ff_sl   C9     P1  0.521  0.510     0.509    0.716  155     82   0.423   0.636
11  ff_sl   C9     P2  0.635  0.621     0.619    0.672  155     82   0.527   0.728
12  ff_sl   C9     P3  0.777  0.654     0.640    0.601  155     82   0.710   0.855
13  ff_sl   C9     P4  0.778  0.667     0.653    0.602  155     82   0.711   0.855
14  ff_sl   C9  P4+B1  0.801  0.704     0.695    0.563  155     82   0.727   0.881
15  ff_sl   A8     P4  0.867  0.791     0.787    0.489  155     82     NaN     NaN
       a   b  delta_auc     lo     hi  p_le0   comp
0     B1  B0     -0.004 -0.089  0.091  0.535  ff_st
1     P1  B1      0.077 -0.030  0.186  0.068  ff_st
2     P2  P1      0.164  0.076  0.242  0.000  ff_st
3     P3  P2      0.043 -0.027  0.114  0.102  ff_st
4     P4  P3     -0.001 -0.007  0.006  0.597  ff_st
5  P4+B1  P4      0.010  0.001  0.019  0.020  ff_st
6     P2  B1      0.240  0.132  0.349  0.000  ff_st
7     P4  B1      0.282  0.141  0.415  0.000  ff_st
0     B1  B0      0.148  0.061  0.236  0.001  ff_sl
1     P1  B1     -0.127 -0.251  0.001  0.974  ff_sl
2     P2  P1      0.114  0.039  0.185  0.000  ff_sl
3     P3  P2      0.143  0.051  0.268  0.000  ff_sl
4     P4  P3      0.001  0.000  0.003  0.071  ff_sl
5  P4+B1  P4      0.023 -0.031  0.067  0.187  ff_sl
6     P2  B1     -0.013 -0.167  0.099  0.570  ff_sl
7     P4  B1      0.131  0.015  0.250  0.016  ff_sl

## V3 bank choice (FF–ST primary, P4 val AUC; A8 only if it beats C9 by > 0.01)
P4 val AUC C9=0.778 A8=0.818 -> bank=A8

## V4 RQ2 independent check (mid = phases 11–22, fixed before val)
     comp       split                                  feature  n_games  mean_diff_SLminusFF_deg     lo      hi  frac_games_negative  val_auc
0   ff_st       train                 mid_throw_shoulder_angle     63.0                   -2.737 -3.665  -1.890                0.825      NaN
1   ff_st       train                    mid_throw_elbow_angle     63.0                    8.506  7.069   9.861                0.063      NaN
2   ff_st  validation                 mid_throw_shoulder_angle     15.0                    2.309 -0.117   4.917                0.400      NaN
3   ff_st  validation                    mid_throw_elbow_angle     15.0                    6.267  3.474   9.279                0.133      NaN
4   ff_st  validation  mid_throw_shoulder_angle [1-feature LR]      NaN                      NaN  0.449   0.612                  NaN    0.523
5   ff_st  validation     mid_throw_elbow_angle [1-feature LR]      NaN                      NaN  0.548   0.732                  NaN    0.632
6   ff_sl       train                 mid_throw_shoulder_angle     47.0                   -4.405 -5.848  -3.073                0.872      NaN
7   ff_sl       train                    mid_throw_elbow_angle     47.0                    6.914  4.923   8.862                0.170      NaN
8   ff_sl  validation                 mid_throw_shoulder_angle     13.0                   -2.476 -5.285   0.065                0.692      NaN
9   ff_sl  validation                    mid_throw_elbow_angle     13.0                    7.192  3.153  10.506                0.077      NaN
10  ff_sl  validation  mid_throw_shoulder_angle [1-feature LR]      NaN                      NaN  0.486   0.717                  NaN    0.590
11  ff_sl  validation     mid_throw_elbow_angle [1-feature LR]      NaN                      NaN  0.571   0.785                  NaN    0.671

## V5 phase-resolved AUC (train -> val, C9 9 features per phase, C = P1's C)
phase     0      1      2      3      4      5      6      7      8      9      10     11     12     13     14     15     16     17     18     19     20     21     22     23     24     25     26     27     28     29     30     31
comp                                                                                                                                                                                                                                 
ff_sl  0.661  0.632  0.638  0.667  0.693  0.651  0.641  0.603  0.595  0.602  0.616  0.648  0.619  0.596  0.589  0.584  0.614  0.667  0.652  0.637  0.635  0.638  0.627  0.638  0.635  0.648  0.647  0.611  0.606  0.584  0.559  0.521
ff_st  0.733  0.721  0.711  0.675  0.654  0.633  0.617  0.633  0.636  0.593  0.609  0.625  0.613  0.555  0.568  0.567  0.579  0.633  0.627  0.595  0.581  0.542  0.550  0.559  0.538  0.550  0.563  0.605  0.614  0.626  0.544  0.573

## V6 sensitivities (each once, train -> val, P4 C reused)
main P4 [A8] (reference)                      AUC=0.818 [0.718,0.892] BA=0.753 n=252
C9 P4 (reference for C9-only rows below)      AUC=0.778 [0.669,0.873] BA=0.720 n=252
C9 DTW-aligned trajectory                     AUC=0.851 [0.782,0.905] BA=0.751 n=252
C9 affine S_trainT camera correction          AUC=0.788 [0.709,0.872] BA=0.680 n=252
slow-only eval AUC=0.876 n=141
FF–ST 2019–23 only                            AUC=0.821 [0.711,0.931] BA=0.761 n=121
P4 HistGradientBoosting                       AUC=0.838 [0.750,0.898] BA=0.759 n=252
C9 PKH->FS P4 on include_both_windows (reference) AUC=0.778 [0.669,0.873] BA=0.720 n=252
C9 PKH->BR* full window P4 (same pitches)     AUC=0.822 [0.747,0.886] BA=0.727 n=252
FF–SL include_sens_plant (2019–23)            AUC=0.881 [0.806,0.950] BA=0.824 n=95
Traceback (most recent call last):
  File "/Users/changmin/Desktop/projects/timeseries-team1/analysis/rq3_modeling/darvish_v9/run_validation.py", line 314, in <module>
    v7(Cs, bank)
  File "/Users/changmin/Desktop/projects/timeseries-team1/analysis/rq3_modeling/darvish_v9/run_validation.py", line 292, in v7
    "C": {f"{c}|{r}": Cs[(c, bank, r)] for c in COMPS for r in RUNGS[1:]},
                      ~~^^^^^^^^^^^^^^
KeyError: ('ff_st', 'A8', 'B1')
## V7 re-locked with extended hashes (uid_order, context, shape)
