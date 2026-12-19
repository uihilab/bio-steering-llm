# Stress index

| Feature | Weight | Floor |
|---|---|---|
| eda_tonic | +0.3062 | 0.05851 |
| hr | +0.2387 | 1.231 |
| temp | +0.1672 | 0.09715 |
| resp | -0.0454 | 0.6252 |
| eda_phasic | +0.1392 | 0.04444 |
| hrv | -0.0962 | 4.329 |
| emg | +0.0071 | 0.001086 |

Raised SDs: 17 of 105; per feature {'eda_tonic': 5, 'hr': 0, 'temp': 2, 'resp': 1, 'eda_phasic': 2, 'hrv': 2, 'emg': 5}
S16 tonic EDA SD 0.0086 (cohort median / own = 13.6)

| State | Windows | Min | Median | 95th pct. | Max | Above 6 |
|---|---|---|---|---|---|---|
| rest | 152 | -1.19 | -0.03 | 0.73 | 1.64 | 0 |
| stress | 152 | 0.79 | 7.41 | 22.71 | 30.94 | 96 |

AUC mean 0.999, lowest 0.980 (S2)

| Subject | Calm alpha | Intermediate alpha | Peak Z | Peak alpha |
|---|---|---|---|---|
| S2 | 0.00 | 2.4081 | 2.4081 | 2.4081 |
| S3 | 0.00 | 2.9166 | 8.8698 | 6.0000 |
| S4 | 0.00 | - | 22.3960 | 6.0000 |
| S5 | 0.00 | 5.6944 | 9.7299 | 6.0000 |
| S6 | 0.00 | 3.0473 | 3.9684 | 3.9684 |
| S7 | 0.00 | 5.2425 | 10.3690 | 6.0000 |
| S8 | 0.00 | 3.1193 | 3.4637 | 3.4637 |
| S9 | 0.00 | 4.4733 | 6.4362 | 6.0000 |
| S10 | 0.00 | - | 9.5054 | 6.0000 |
| S11 | 0.00 | - | 9.9885 | 6.0000 |
| S13 | 0.00 | - | 24.0581 | 6.0000 |
| S14 | 0.00 | 5.7978 | 9.1618 | 6.0000 |
| S15 | 0.00 | 3.1019 | 4.2397 | 4.2397 |
| S16 | 0.00 | - | 30.9359 | 6.0000 |
| S17 | 0.00 | - | 11.1054 | 6.0000 |

States: {'calm': 15, 'intermediate': 9, 'peak_stress': 15}
Unseen resting windows: {'n': 130, 'max_z': 1.5160447728812012, 'alpha_ge_1': 4, 'alpha_ge_3': 0}
Redraws: largest 95th-percentile peak 38.4 (S16); always capped 10; peak alpha varies for S2, S6, S8, S9, S15
