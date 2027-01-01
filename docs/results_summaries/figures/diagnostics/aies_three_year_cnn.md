# CNN for 3-year trends compared to the CNN for 10-year trends (trend from year t+1, test members)

p values are from paired t tests over the nine train-validate-test splits.

## AUROC (median over splits), and each model against logistic regression on SIE for the same trend length

| model | 10-year | difference from SIE (mean) | p | 3-year | difference from SIE (mean) | p |
|---|---|---|---|---|---|---|
| SIE | 0.612 | reference | | 0.640 | reference | |
| Arctic SST index | 0.620 | -0.018 | 0.307 | 0.592 | -0.040 | 0.032 |
| Niño 3.4 | 0.572 | -0.081 | 0.022 | 0.576 | -0.067 | 0.017 |
| IPO | 0.567 | -0.081 | 0.012 | 0.571 | -0.070 | 0.014 |
| AMO | 0.526 | -0.105 | 0.001 | 0.516 | -0.108 | 0.003 |
| SIE and IPO | 0.619 | +0.002 | 0.615 | 0.645 | +0.006 | 0.319 |
| SIE and Arctic SST index | 0.621 | +0.007 | 0.140 | 0.641 | +0.001 | 0.825 |
| SIE and Niño 3.4 | 0.618 | +0.002 | 0.633 | 0.650 | +0.008 | 0.265 |
| SIE and AMO | 0.610 | +0.000 | 0.909 | 0.634 | -0.000 | 0.891 |
| CNN, JJA SST map | 0.624 | -0.029 | 0.048 | 0.585 | -0.037 | 0.005 |

## Change in the AUROC of the CNN when one region of the SST map is set to zero

Median over the five seeds of each split, then over the nine splits. The last column tests whether the change differs between the two CNNs.

| region | 10-year: median | mean | p (against zero) | 3-year: median | mean | p (against zero) | 3-year minus 10-year (mean) | p |
|---|---|---|---|---|---|---|---|---|
| arctic | -0.055 | -0.045 | 0.003 | -0.070 | -0.068 | 0.000 | -0.022 | 0.133 |
| north_pacific | +0.004 | +0.005 | 0.152 | -0.002 | +0.003 | 0.409 | -0.003 | 0.571 |
| tropical_pacific | -0.003 | -0.001 | 0.763 | +0.002 | +0.002 | 0.623 | +0.003 | 0.611 |
| north_atlantic | -0.005 | -0.010 | 0.128 | +0.001 | +0.001 | 0.558 | +0.012 | 0.039 |
| not_arctic | +0.016 | +0.025 | 0.145 | +0.035 | +0.032 | 0.000 | +0.007 | 0.597 |
