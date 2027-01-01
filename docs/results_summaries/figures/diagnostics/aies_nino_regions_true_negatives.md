# Niño regions and the CNN with the JJA SST map (10-year trend from year t+1)

Attribution maps are for correctly predicted non-slowdowns.

Ocean grid cells in each box: nino12 88, nino3 480, nino34 400, nino4 400 of 38013.

## 1. Mean absolute relevance per ocean grid cell, relative to all ocean grid cells (1 = the same). Median over CNNs (lowest to highest)

From the signed composite.

| method | nino12 | nino3 | nino34 | nino4 |
|---|---|---|---|---|
| lrp_z | 2.30 (1.75 to 2.56) | 2.32 (1.82 to 2.51) | 2.15 (1.70 to 2.33) | 2.07 (1.68 to 2.21) |
| lrp_a2b1 | 1.36 (0.49 to 1.84) | 1.05 (0.54 to 1.47) | 0.85 (0.46 to 1.39) | 1.29 (0.71 to 1.76) |
| deep_taylor | 1.29 (0.52 to 1.90) | 1.03 (0.58 to 2.47) | 1.07 (0.61 to 2.71) | 1.75 (1.00 to 2.51) |
| input_x_gradient | 2.30 (1.75 to 2.56) | 2.32 (1.82 to 2.51) | 2.15 (1.70 to 2.33) | 2.07 (1.68 to 2.21) |

Same, weighted by the area of each grid cell and relative to the whole ocean (shown in the figure):

| method | nino12 | nino3 | nino34 | nino4 |
|---|---|---|---|---|
| lrp_z | 2.15 (1.68 to 2.40) | 2.18 (1.73 to 2.35) | 2.01 (1.62 to 2.18) | 1.93 (1.60 to 2.06) |
| lrp_a2b1 | 1.56 (0.72 to 2.01) | 1.19 (0.83 to 1.57) | 0.98 (0.64 to 1.48) | 1.45 (1.04 to 1.89) |
| deep_taylor | 1.37 (0.54 to 1.90) | 1.09 (0.63 to 2.46) | 1.13 (0.65 to 2.71) | 1.84 (1.08 to 2.74) |
| input_x_gradient | 2.15 (1.68 to 2.40) | 2.18 (1.73 to 2.35) | 2.01 (1.62 to 2.18) | 1.93 (1.60 to 2.06) |

## 2. Change in the AUROC of the CNN when the box is set to zero

| box | median over the 45 CNNs | lowest to highest | mean over splits | p (t test over the nine splits, against zero) |
|---|---|---|---|---|
| nino12 | +0.0007 | -0.0041 to +0.0040 | +0.0005 | 0.086 |
| nino3 | -0.0010 | -0.0145 to +0.0173 | +0.0003 | 0.844 |
| nino34 | -0.0001 | -0.0068 to +0.0200 | +0.0013 | 0.552 |
| nino4 | +0.0005 | -0.0062 to +0.0054 | +0.0004 | 0.555 |

## 3. Logistic regression, slowdowns in the 10-year trend from year t+1 (test AUROC, median over splits; paired t test over the nine splits)

SIE alone: 0.612

| index | alone | difference from SIE (mean) | p | with SIE | difference from SIE (mean) | p |
|---|---|---|---|---|---|---|
| Niño 3.4 | 0.572 | -0.081 | 0.022 | 0.618 | +0.002 | 0.633 |
| Niño 3 | 0.559 | -0.092 | 0.014 | 0.614 | +0.001 | 0.676 |
| Niño 4 | 0.582 | -0.077 | 0.020 | 0.621 | +0.003 | 0.606 |
| cold tongue | 0.537 | -0.102 | 0.011 | 0.614 | +0.000 | 0.986 |
| warm pool | 0.573 | -0.076 | 0.010 | 0.622 | +0.002 | 0.726 |
