pitches 2019–23: {'SL': 448, 'FF': 409, 'ST': 280} · games 110
mean over phases (game-centred, 2019–23):
      mean_disp_torso  mean_abs_d
type                             
SL              0.032       0.167
ST              0.028       0.174
by joint (torso units, mean over phases):
type               SL     ST
joint                       
glove_wrist     0.055  0.053
throw_wrist     0.054  0.042
glove_elbow     0.045  0.039
lead_ankle      0.042  0.036
throw_elbow     0.045  0.035
glove_shoulder  0.029  0.028
lead_knee       0.031  0.025
back_knee       0.016  0.021
throw_shoulder  0.016  0.017
back_ankle      0.014  0.016
lead_hip        0.015  0.016
back_hip        0.017  0.012
within-type spread (torso units, mean over joints×phases): {'FF': 0.1748437647126603, 'ST': 0.16784709766298248, 'SL': 0.15548995097584636}
FF–ST model scores (median): {'FF': {'median': -1.3377502657342224, 'n': 136}, 'ST': {'median': 1.9440462327345058, 'n': 96}, 'SL': {'median': 0.9239249664850556, 'n': 448}} · AUC FF(test) vs SL on the FF–ST axis = 0.781
controls:
                                  mean    min    max  count
control                                                    
FF–ST, 2019–23 only              0.849  0.849  0.849      1
FF–ST, final (reference)         0.898  0.898  0.898      1
FF–ST, train size = FF–SL (737)  0.882  0.851  0.906     50
FF–SL test by FS quality: [{'subset': 'plant-verified FS', 'n': 82, 'auc_P4_norm': 0.7823494335122242}, {'subset': 'other', 'n': 38, 'auc_P4_norm': 0.7391304347826086}]
S5 game 565833 picks ['play-d5a50b8b-f755-45e9-b552-fd172e63838a', 'play-48030d60-e4b2-4215-864c-b3057881121d', 'play-a7298d6a-583a-48af-9a67-662201a459ff']