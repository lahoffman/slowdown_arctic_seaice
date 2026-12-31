# Paired tests for the comparisons shown in the figures

Wilcoxon signed-rank test, two-sided, over the nine train-validate-test splits (same test members for both models). The smallest possible p with nine splits is 0.004. Many tests are run here, so values near 0.05 are not findings.

## Fig 4a and Fig 3a. Slowdowns, trend initialized from year t+1: each model against logistic regression on SIE

| model | median AUROC | median difference from SIE | splits where it is higher | p |
|---|---|---|---|---|
| SIE | 0.612 | reference | | |
| Arctic SST index | 0.620 | -0.019 | 2 of 9 | 0.359 |
| Niño 3.4 | 0.572 | -0.110 | 2 of 9 | 0.039 |
| IPO | 0.567 | -0.096 | 2 of 9 | 0.027 |
| AMO | 0.526 | -0.098 | 0 of 9 | 0.004 |
| SIE and Arctic SST index | 0.621 | +0.009 | 7 of 9 | 0.203 |
| SIE and Niño 3.4 | 0.618 | +0.002 | 5 of 9 | 0.652 |
| SIE and IPO | 0.619 | +0.004 | 5 of 9 | 0.652 |
| SIE and AMO | 0.610 | -0.000 | 4 of 9 | 1.000 |
| CNN, JJA SST map | 0.624 | -0.019 | 3 of 9 | 0.129 |

## Fig 3a and Fig S9a. Slowdowns, trend initialized from year t: each model against logistic regression on SIE

| model | median AUROC | median difference from SIE | splits where it is higher | p |
|---|---|---|---|---|
| SIE | 0.765 | reference | | |
| Arctic SST index | 0.696 | -0.093 | 0 of 9 | 0.004 |
| Niño 3.4 | 0.576 | -0.202 | 0 of 9 | 0.004 |
| IPO | 0.584 | -0.203 | 0 of 9 | 0.004 |
| AMO | 0.512 | -0.265 | 0 of 9 | 0.004 |
| SIE and Arctic SST index | 0.760 | +0.001 | 5 of 9 | 0.570 |
| SIE and Niño 3.4 | 0.773 | +0.003 | 5 of 9 | 0.652 |
| SIE and IPO | 0.776 | +0.001 | 5 of 9 | 0.820 |
| SIE and AMO | 0.768 | +0.001 | 6 of 9 | 0.652 |
| CNN, JJA SST map | 0.724 | -0.052 | 0 of 9 | 0.004 |

## Fig S8. CNN configurations, trend initialized from year t+1

| model | median AUROC | median difference from logistic regression on SIE | splits where it is higher | p |
|---|---|---|---|---|
| CNN, JJA SST map | 0.624 | -0.019 | 3 of 9 | 0.129 |
| CNN, JJA SST map and SIE | 0.617 | -0.015 | 3 of 9 | 0.098 |
| CNN, JJA SST map south of 50N and SIE | 0.628 | -0.009 | 3 of 9 | 0.301 |
| CNN, JJA SST map and SIE, trained to predict the trend | 0.621 | +0.018 | 8 of 9 | 0.012 |

## Fig S10b. Linear regression of the trend: R² added by each SST index

| trend length | index | median R² added to SIE alone | splits where it adds | p (against zero) |
|---|---|---|---|---|
| 10 yr | arctic | +0.003 | 7 of 9 | 0.020 |
| 10 yr | nino34 | +0.005 | 8 of 9 | 0.012 |
| 10 yr | ipo | +0.002 | 7 of 9 | 0.020 |
| 10 yr | amo | +0.008 | 8 of 9 | 0.020 |
| 5 yr | arctic | +0.009 | 7 of 9 | 0.027 |
| 5 yr | nino34 | +0.002 | 8 of 9 | 0.039 |
| 5 yr | ipo | +0.003 | 6 of 9 | 0.074 |
| 5 yr | amo | +0.005 | 6 of 9 | 0.203 |
| 3 yr | arctic | +0.006 | 7 of 9 | 0.203 |
| 3 yr | nino34 | +0.014 | 7 of 9 | 0.203 |
| 3 yr | ipo | +0.012 | 8 of 9 | 0.129 |
| 3 yr | amo | +0.001 | 5 of 9 | 0.734 |

## Fig S11. Trend length and rapid ice loss: each input against SIE alone

| target | trend length | model | median AUROC | median difference from SIE | splits where it is higher | p |
|---|---|---|---|---|---|---|
| slowdown | 10 yr | Arctic SST index | 0.620 | -0.019 | 2 of 9 | 0.359 |
| slowdown | 10 yr | Niño 3.4 | 0.572 | -0.110 | 2 of 9 | 0.039 |
| slowdown | 10 yr | IPO | 0.567 | -0.096 | 2 of 9 | 0.027 |
| slowdown | 10 yr | AMO | 0.526 | -0.098 | 0 of 9 | 0.004 |
| slowdown | 10 yr | SIE and IPO | 0.619 | +0.004 | 5 of 9 | 0.652 |
| slowdown | 5 yr | Arctic SST index | 0.604 | -0.020 | 2 of 9 | 0.098 |
| slowdown | 5 yr | Niño 3.4 | 0.580 | -0.075 | 0 of 9 | 0.004 |
| slowdown | 5 yr | IPO | 0.572 | -0.075 | 0 of 9 | 0.004 |
| slowdown | 5 yr | AMO | 0.558 | -0.111 | 0 of 9 | 0.004 |
| slowdown | 5 yr | SIE and IPO | 0.629 | +0.006 | 6 of 9 | 0.426 |
| slowdown | 3 yr | Arctic SST index | 0.592 | -0.029 | 1 of 9 | 0.020 |
| slowdown | 3 yr | Niño 3.4 | 0.576 | -0.056 | 1 of 9 | 0.039 |
| slowdown | 3 yr | IPO | 0.571 | -0.063 | 1 of 9 | 0.012 |
| slowdown | 3 yr | AMO | 0.516 | -0.122 | 0 of 9 | 0.004 |
| slowdown | 3 yr | SIE and IPO | 0.645 | +0.010 | 7 of 9 | 0.250 |
| rapid ice loss | 10 yr | Arctic SST index | 0.604 | -0.057 | 2 of 9 | 0.039 |
| rapid ice loss | 10 yr | Niño 3.4 | 0.556 | -0.107 | 0 of 9 | 0.004 |
| rapid ice loss | 10 yr | IPO | 0.543 | -0.096 | 0 of 9 | 0.004 |
| rapid ice loss | 10 yr | AMO | 0.538 | -0.087 | 0 of 9 | 0.004 |
| rapid ice loss | 10 yr | SIE and IPO | 0.660 | +0.005 | 7 of 9 | 0.164 |
| rapid ice loss | 5 yr | Arctic SST index | 0.598 | +0.009 | 5 of 9 | 0.910 |
| rapid ice loss | 5 yr | Niño 3.4 | 0.533 | -0.070 | 0 of 9 | 0.004 |
| rapid ice loss | 5 yr | IPO | 0.537 | -0.081 | 1 of 9 | 0.008 |
| rapid ice loss | 5 yr | AMO | 0.534 | -0.083 | 0 of 9 | 0.004 |
| rapid ice loss | 5 yr | SIE and IPO | 0.614 | -0.000 | 4 of 9 | 1.000 |
| rapid ice loss | 3 yr | Arctic SST index | 0.547 | -0.019 | 4 of 9 | 0.734 |
| rapid ice loss | 3 yr | Niño 3.4 | 0.564 | -0.008 | 3 of 9 | 0.652 |
| rapid ice loss | 3 yr | IPO | 0.580 | -0.016 | 3 of 9 | 0.652 |
| rapid ice loss | 3 yr | AMO | 0.526 | -0.080 | 2 of 9 | 0.055 |
| rapid ice loss | 3 yr | SIE and IPO | 0.601 | +0.014 | 6 of 9 | 0.250 |

## Fig 4b and Fig S9b. Region of the SST map set to zero (median over the five seeds of each split)

| CNN trained on | region set to zero | median change in AUROC | splits where AUROC rises | p (against zero) |
|---|---|---|---|---|
| trend from year t | arctic | -0.102 | 0 of 9 | 0.004 |
| trend from year t | north_pacific | -0.005 | 3 of 9 | 0.098 |
| trend from year t | tropical_pacific | +0.002 | 7 of 9 | 0.129 |
| trend from year t | north_atlantic | -0.001 | 4 of 9 | 0.820 |
| trend from year t+1 | arctic | -0.055 | 1 of 9 | 0.008 |
| trend from year t+1 | north_pacific | +0.004 | 7 of 9 | 0.250 |
| trend from year t+1 | tropical_pacific | -0.003 | 3 of 9 | 0.570 |
| trend from year t+1 | north_atlantic | -0.005 | 3 of 9 | 0.164 |
