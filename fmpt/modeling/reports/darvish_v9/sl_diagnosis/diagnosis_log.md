## D1 split composition
    comp       split  games  pitches  slider_share  games_both_classes  games_one_class  pitches_in_one_class_games  quick_share  season_2019  season_2020  season_2021  season_2022  season_2023
0  ff_st       train    112     1044         0.362                  90               22                          78        0.234           90           30           94          157           67
1  ff_st  validation     24      252         0.413                  19                5                          10        0.230           38            1           36           19           27
2  ff_st        test     25      232         0.414                  23                2                           6        0.310           36           16           29           18           31
3  ff_sl       train     75      567         0.541                  64               11                          27        0.229          138           57           93          204           75
4  ff_sl  validation     17      155         0.529                  14                3                           5        0.194           57            3           34           27           34
5  ff_sl        test     17      135         0.437                  17                0                           0        0.319           30           15           32           22           36

## D2 pooled vs within-game AUC (LR, locked C)
    comp       split rung  pooled_auc  within_game_auc  games_used  game_centred_auc  between_game_var_share
0  ff_st  validation   B1       0.496            0.504          19             0.503                   0.251
1  ff_st  validation   P4       0.818            0.840          19             0.833                   0.302
2  ff_st        test   B1       0.548            0.571          23             0.564                   0.133
3  ff_st        test   P4       0.837            0.908          23             0.886                   0.355
4  ff_sl  validation   B1       0.648            0.670          14             0.652                   0.063
5  ff_sl  validation   P4       0.867            0.864          14             0.843                   0.245
6  ff_sl        test   B1       0.726            0.727          17             0.725                   0.124
7  ff_sl        test   P4       0.671            0.815          17             0.800                   0.362

## D3 game-level: slider share vs mean P4 score per game
    comp       split  spearman_share_vs_score      p  sd_of_game_mean_score  sd_of_FF_game_mean_score
0  ff_st  validation                    0.425  0.038                  1.183                     1.042
1  ff_st        test                    0.446  0.026                  1.415                     1.475
2  ff_sl  validation                    0.578  0.015                  1.144                     0.863
3  ff_sl        test                   -0.205  0.429                  1.348                     1.841

## D4 effect stability: within-game standardized difference (SL−FF) per feature, train vs val vs test
[ff_st] effect-vector corr train~val 0.35 · train~test 0.90 · sign agreement train/val 62% · train/test 79% · features 24
[ff_sl] effect-vector corr train~val 0.69 · train~test 0.79 · sign agreement train/val 71% · train/test 75% · features 24

## D5 extraction / QC variables (not model inputs) by class and split
     comp       split  class    n  ankle_height_med  valid_frac_med  fs_br_ms_med  fs_method_default_share
0   ff_st       train     FF  666            -0.020             1.0         133.5                    0.656
1   ff_st       train  SL/ST  378            -0.020             1.0         133.5                    0.622
2   ff_st  validation     FF  148            -0.027             1.0         133.5                    0.547
3   ff_st  validation  SL/ST  104            -0.033             1.0         133.5                    0.663
4   ff_st        test     FF  136            -0.009             1.0         133.5                    0.632
5   ff_st        test  SL/ST   96            -0.022             1.0         133.4                    0.646
6   ff_sl       train     FF  260             0.006             1.0         133.5                    0.673
7   ff_sl       train  SL/ST  307             0.006             1.0         133.5                    0.524
8   ff_sl  validation     FF   73             0.003             1.0         133.5                    0.630
9   ff_sl  validation  SL/ST   82            -0.001             1.0         133.5                    0.598
10  ff_sl        test     FF   76             0.012             1.0         133.5                    0.645
11  ff_sl        test  SL/ST   59             0.015             1.0         133.5                    0.525
[ff_st validation class 0] spearman(P4 score, FS ankle height) = 0.09
[ff_st validation class 1] spearman(P4 score, FS ankle height) = -0.01
[ff_st test class 0] spearman(P4 score, FS ankle height) = -0.14
[ff_st test class 1] spearman(P4 score, FS ankle height) = -0.23
[ff_sl validation class 0] spearman(P4 score, FS ankle height) = -0.10
[ff_sl validation class 1] spearman(P4 score, FS ankle height) = 0.09
[ff_sl test class 0] spearman(P4 score, FS ankle height) = -0.08
[ff_sl test class 1] spearman(P4 score, FS ankle height) = 0.11

## D6 context: slider share by count, and impossible pre-pitch counts
[ff_st] max balls by class {0: 3.0, 1: 3.0} · max strikes {0: 2.0, 1: 2.0}
[ff_sl] max balls by class {0: 3.0, 1: 3.0} · max strikes {0: 2.0, 1: 2.0}
split          test  train  validation
balls strikes                         
0.0   0.0      0.53   0.56        0.56
      1.0      0.27   0.21        0.47
      2.0      0.00   0.31        0.20
1.0   0.0      0.55   0.78        0.54
      1.0      0.29   0.43        0.50
      2.0      0.18   0.32        0.25
2.0   0.0      0.67   0.88        0.60
      1.0      0.62   0.85        0.75
      2.0      0.29   0.44        0.56
3.0   0.0      0.80   0.88        0.80
      1.0      0.71   0.71        1.00
      2.0      0.00   0.79        1.00

## D7 season: slider share by season/split, pose -> season predictability, season-stratified AUC
[ff_st validation] pooled P4 AUC 0.818 · season-stratified 0.842
[ff_st test] pooled P4 AUC 0.837 · season-stratified 0.873
[ff_st] pose (P4 inputs) -> season 2019 AUC 0.917
[ff_sl validation] pooled P4 AUC 0.867 · season-stratified 0.864
[ff_sl test] pooled P4 AUC 0.671 · season-stratified 0.752
[ff_sl] pose (P4 inputs) -> season 2019 AUC 0.999