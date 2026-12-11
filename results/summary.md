## Signer-dependent (official train/test split)

| Signers | Model | Aug | Input | Test acc % (mean ± std over seeds) |
|---|---|---|---|---|
| 01 | cnn | no | none | 95.38 (n=1) |
| 01 | lstm | no | none | 90.88 (n=1) |
| 01 | mlp | no | none | 93.38 (n=1) |
| 01 | transformer | no | none | 97.88 (n=1) |
| 01,02,03 | cnn | no | none | 98.04 ± 0.36 (n=3) |
| 01,02,03 | cnn | yes | center+flags | 99.01 ± 0.04 (n=3) |
| 01,02,03 | cnn | yes | center+flags +cons1 | 98.78 ± 0.16 (n=3) |
| 01,02,03 | cnn | yes | none | 98.29 ± 0.20 (n=3) |
| 01,02,03 | lstm | no | none | 97.22 ± 0.54 (n=3) |
| 01,02,03 | lstm | yes | none | 97.47 ± 0.73 (n=3) |
| 01,02,03 | mlp | no | none | 97.10 ± 0.05 (n=3) |
| 01,02,03 | mlp | yes | none | 96.76 ± 0.48 (n=3) |
| 01,02,03 | transformer | no | none | 98.79 ± 0.20 (n=3) |
| 01,02,03 | transformer | yes | center+flags | 99.01 ± 0.05 (n=3) |
| 01,02,03 | transformer | yes | center+flags +cons1 | 99.07 ± 0.04 (n=3) |
| 01,02,03 | transformer | yes | none | 99.14 ± 0.07 (n=3) |

## Signer-independent (leave-one-signer-out)

| Model | Aug | Input | Test signer 01 | Test signer 02 | Test signer 03 | Avg | Worst signer | Avg std over seeds | Seeds complete |
|---|---|---|---|---|---|---|---|---|---|
| cnn | no | none | 79.41 ± 1.31 | 80.37 ± 0.94 | 84.31 ± 2.88 | 81.36 | 79.41 | 1.37 | 3 |
| cnn | yes | center+flags | 82.94 ± 1.43 | 83.25 ± 0.80 | 86.77 ± 0.82 | 84.32 | 82.94 | 0.48 | 3 |
| cnn | yes | center+flags +2views(no KL) | 83.50 ± 0.68 | 83.31 ± 0.15 | 85.11 ± 0.75 | 83.97 | 83.31 | 0.28 | 3 |
| cnn | yes | center+flags +bone:random | 82.27 ± 1.25 | 84.05 ± 1.54 | 86.18 ± 1.62 | 84.17 | 82.27 | 0.56 | 3 |
| cnn | yes | center+flags +bone:random +cons1 | 83.19 ± 1.09 | 83.76 ± 0.69 | 85.75 ± 1.77 | 84.24 | 83.19 | 0.47 | 3 |
| cnn | yes | center+flags +bone:signer | 82.60 ± 1.43 | 84.79 ± 1.41 | 86.03 ± 0.66 | 84.48 | 82.60 | 0.24 | 3 |
| cnn | yes | center+flags +bone:signer +cons1 | 84.92 ± 0.80 | 85.70 ± 0.88 | 86.24 ± 0.64 | 85.62 | 84.92 | 0.49 | 3 |
| cnn | yes | center+flags +bone:signer +tempo +cons1 | 84.17 ± 0.55 | 83.94 ± 0.79 | 86.92 ± 0.58 | 85.01 | 83.94 | 0.03 | 3 |
| cnn | yes | center+flags +cons0.5 | 83.57 ± 1.20 | 84.47 ± 0.94 | 86.79 ± 1.34 | 84.94 | 83.57 | 0.25 | 3 |
| cnn | yes | center+flags +cons1 | 84.23 ± 0.38 | 84.08 ± 0.24 | 87.67 ± 0.74 | 85.33 | 84.08 | 0.20 | 3 |
| cnn | yes | center+flags +cons2 | 84.18 ± 0.61 | 83.89 ± 0.77 | 85.48 ± 0.96 | 84.52 | 83.89 | 0.48 | 3 |
| cnn | yes | center+flags +tempo | 82.98 ± 0.40 | 82.60 ± 0.88 | 85.03 ± 0.81 | 83.54 | 82.60 | 0.53 | 3 |
| cnn | yes | center+flags [face] | 25.50 ± 1.99 | 29.63 ± 0.84 | 22.43 ± 1.93 | 25.85 | 22.43 | 1.09 | 3 |
| cnn | yes | center+flags [hands] | 81.19 ± 2.19 | 81.68 ± 0.16 | 88.60 ± 1.84 | 83.82 | 81.19 | 1.14 | 3 |
| cnn | yes | center_hand+flags | 82.52 ± 1.03 | 80.97 ± 0.55 | 87.14 ± 0.84 | 83.54 | 80.97 | 0.10 | 3 |
| cnn | yes | none | 80.66 ± 1.30 | 81.58 ± 1.03 | 86.27 ± 0.71 | 82.84 | 80.66 | 0.32 | 3 |
| cnn | yes | none+flags | 80.54 ± 1.96 | 83.11 ± 1.90 | 85.77 ± 1.19 | 83.14 | 80.54 | 0.68 | 3 |
| lstm | no | none | 64.20 ± 1.10 | 64.13 ± 0.70 | 66.66 ± 1.81 | 65.00 | 64.13 | 1.17 | 3 |
| lstm | yes | none | 68.42 ± 0.95 | 67.82 ± 1.55 | 69.47 ± 1.28 | 68.57 | 67.82 | 0.78 | 3 |
| mlp | no | none | 69.06 ± 0.47 | 59.18 ± 0.82 | 71.45 ± 1.44 | 66.56 | 59.18 | 0.32 | 3 |
| mlp | yes | none | 71.54 ± 0.48 | 60.61 ± 0.49 | 69.52 ± 0.73 | 67.23 | 60.61 | 0.27 | 3 |
| transformer | no | none | 78.88 ± 2.12 | 77.89 ± 1.68 | 80.22 ± 2.10 | 78.99 | 77.89 | 0.53 | 3 |
| transformer | yes | center+flags | 81.22 ± 1.97 | 81.58 ± 1.49 | 83.77 ± 1.56 | 82.19 | 81.22 | 0.03 | 3 |
| transformer | yes | center+flags +2views(no KL) | 83.87 ± 0.57 | 82.14 ± 2.04 | 84.15 ± 1.26 | 83.38 | 82.14 | 0.52 | 3 |
| transformer | yes | center+flags +bone:random | 84.02 ± 1.47 | 81.19 ± 2.22 | 84.81 ± 1.56 | 83.34 | 81.19 | 1.24 | 3 |
| transformer | yes | center+flags +bone:random +cons1 | 83.56 ± 0.56 | 80.20 ± 1.15 | 85.20 ± 1.69 | 82.99 | 80.20 | 0.63 | 3 |
| transformer | yes | center+flags +bone:signer | 83.84 ± 0.13 | 80.94 ± 2.34 | 83.07 ± 0.41 | 82.62 | 80.94 | 0.69 | 3 |
| transformer | yes | center+flags +bone:signer +cons1 | 83.89 ± 0.38 | 81.78 ± 0.69 | 85.13 ± 1.65 | 83.60 | 81.78 | 0.34 | 3 |
| transformer | yes | center+flags +bone:signer +tempo +cons1 | 83.81 ± 1.20 | 82.37 ± 1.67 | 85.07 ± 1.03 | 83.75 | 82.37 | 0.52 | 3 |
| transformer | yes | center+flags +cons0.5 | 83.44 ± 2.61 | 81.71 ± 1.43 | 85.31 ± 0.44 | 83.49 | 81.71 | 1.01 | 3 |
| transformer | yes | center+flags +cons1 | 85.72 ± 0.35 | 83.22 ± 1.51 | 85.42 ± 0.63 | 84.79 | 83.22 | 0.77 | 3 |
| transformer | yes | center+flags +cons2 | 83.17 ± 2.64 | 83.00 ± 1.51 | 86.37 ± 1.81 | 84.18 | 83.00 | 1.00 | 3 |
| transformer | yes | center+flags +tempo | 83.20 ± 1.10 | 81.01 ± 0.95 | 82.80 ± 2.97 | 82.34 | 81.01 | 1.20 | 3 |
| transformer | yes | center+flags [face] | 22.51 ± 1.94 | 27.91 ± 0.79 | 22.79 ± 1.18 | 24.40 | 22.51 | 1.22 | 3 |
| transformer | yes | center+flags [hands] | 81.79 ± 1.81 | 79.06 ± 1.12 | 82.78 ± 1.46 | 81.21 | 79.06 | 0.83 | 3 |
| transformer | yes | center_hand+flags | 82.46 ± 0.34 | 78.91 ± 0.69 | 86.63 ± 0.47 | 82.66 | 78.91 | 0.30 | 3 |
| transformer | yes | none | 79.68 ± 2.07 | 76.66 ± 0.83 | 81.08 ± 1.74 | 79.14 | 76.66 | 0.61 | 3 |
| transformer | yes | none+flags | 78.37 ± 0.50 | 79.20 ± 1.27 | 79.70 ± 1.50 | 79.09 | 78.37 | 0.30 | 3 |

Reference (Alyami et al. 2024, Transformer, hand+face, with aug): SI 75.3 / 59.4 / 70.0, avg 68.2; SD 99.74
Note: 18 invalid '--cons without intervention' runs from before the 2026-11-15 fix were ignored.