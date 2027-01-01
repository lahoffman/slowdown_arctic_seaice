# Niño regions and the CNN with the JJA SST map (10-year trend from year t+1)

Attribution maps are for correctly predicted slowdowns.

Ocean grid cells in each box: nino12 88, nino3 480, nino34 400, nino4 400 of 38013.

## 1. Mean absolute relevance per ocean grid cell, relative to all ocean grid cells (1 = the same). Median over CNNs (lowest to highest)

Absolute value taken for each slowdown, then averaged.

| method | nino12 | nino3 | nino34 | nino4 |
|---|---|---|---|---|
| lrp_z | 2.21 (1.70 to 2.54) | 2.15 (1.76 to 2.41) | 2.01 (1.69 to 2.37) | 2.00 (1.75 to 2.21) |
| lrp_a2b1 | 1.26 (0.53 to 1.73) | 1.08 (0.54 to 1.40) | 0.96 (0.54 to 1.48) | 1.40 (0.87 to 1.80) |
| deep_taylor | 1.53 (0.34 to 2.62) | 1.39 (0.46 to 2.46) | 1.29 (0.26 to 2.34) | 1.70 (0.47 to 2.58) |
| input_x_gradient | 2.21 (1.70 to 2.54) | 2.15 (1.76 to 2.41) | 2.01 (1.69 to 2.37) | 2.00 (1.75 to 2.21) |

Same, weighted by the area of each grid cell and relative to the whole ocean (shown in the figure):

| method | nino12 | nino3 | nino34 | nino4 |
|---|---|---|---|---|
| lrp_z | 2.12 (1.66 to 2.42) | 2.07 (1.69 to 2.30) | 1.92 (1.62 to 2.26) | 1.91 (1.68 to 2.11) |
| lrp_a2b1 | 1.42 (0.75 to 1.91) | 1.22 (0.89 to 1.60) | 1.09 (0.72 to 1.61) | 1.64 (1.26 to 2.05) |
| deep_taylor | 1.62 (0.41 to 2.81) | 1.48 (0.56 to 2.63) | 1.36 (0.31 to 2.51) | 1.83 (0.56 to 2.77) |
| input_x_gradient | 2.12 (1.66 to 2.42) | 2.07 (1.69 to 2.30) | 1.92 (1.62 to 2.26) | 1.91 (1.68 to 2.11) |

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
