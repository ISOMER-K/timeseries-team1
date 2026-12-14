## V0
pitch_class   FF   SL
split                
test          58   62
train        294  319
validation    57   67
overlap 0 · prior FML games 0 · forbidden cols 0
## V1
   bank   rung        C  cv_auc
0    C9     B1   10.000   0.713
1    C9     P1  100.000   0.565
2    C9     P2    0.100   0.651
3    C9     P3    0.100   0.803
4    C9     P4    0.100   0.803
5    C9  P4+B1    0.100   0.819
6    A8     P1    0.100   0.587
7    A8     P2  100.000   0.725
8    A8     P3    0.032   0.813
9    A8     P4    0.032   0.813
10   A8  P4+B1    0.100   0.827
## V2 (C9)
    rung    auc  auc_lo  auc_hi     ba
0     B0  0.500   0.500   0.500  0.500
1     B1  0.703   0.592   0.784  0.656
2     P1  0.537   0.469   0.627  0.532
3     P2  0.635   0.537   0.749  0.612
4     P3  0.810   0.708   0.903  0.695
5     P4  0.810   0.708   0.902  0.695
6  P4+B1  0.830   0.735   0.914  0.735
## V3 P4 val AUC C9 0.810 · A8 0.822 → bank A8
## V4
        split                                  feature  n_games  diff_deg     lo      hi  val_auc
0       train                 mid_throw_shoulder_angle     50.0    -4.659 -6.345  -3.003      NaN
1       train                    mid_throw_elbow_angle     50.0     8.202  6.017  10.451      NaN
2  validation                 mid_throw_shoulder_angle     12.0    -2.393 -4.107  -0.834      NaN
3  validation                    mid_throw_elbow_angle     12.0     5.813  3.108   8.592      NaN
4  validation  mid_throw_shoulder_angle [1-feature LR]      NaN       NaN    NaN     NaN    0.640
5  validation     mid_throw_elbow_angle [1-feature LR]      NaN       NaN    NaN     NaN    0.726
## V5 max phase AUC 0.731 at phase 12
## V6
                                      sensitivity    auc     ba    n
0                               C9 P4 (reference)  0.810  0.695  124
1                                          C9 DTW  0.876  0.817  124
2  C9 PKH->FS P4, both-window pitches (reference)  0.808  0.695  123
3                    C9 PKH->BR* P4, same pitches  0.827  0.726  123
4                        A8 P4 include_sens_plant  0.801  0.736   69
5          A8 P4 slow delivery only (eval subset)  0.760  0.705   53
6                                  A8 P4 LightGBM  0.810  0.733  124
## normalised (val)
    rung    auc  auc_lo  auc_hi     ba
0     B0  0.500   0.500   0.500  0.500
1     B1  0.703   0.592   0.784  0.656
2     P1  0.567   0.469   0.662  0.569
3     P2  0.719   0.584   0.822  0.684
4     P3  0.881   0.761   0.951  0.789
5     P4  0.880   0.762   0.952  0.789
6  P4+B1  0.884   0.759   0.955  0.789
             arm  pooled  season_stratified  within_game
0    original_A8   0.822              0.842        0.843
1  normalised_A8   0.880              0.886        0.898
## V7 locked bank=A8 sha=e57c6960b41b4a3b