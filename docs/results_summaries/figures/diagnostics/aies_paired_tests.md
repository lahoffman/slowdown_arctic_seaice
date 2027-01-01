# Paired tests for the comparisons shown in the figures

Paired t-test, two-sided, over the nine train-validate-test splits (same test members for both models). The Wilcoxon signed-rank p is given in the last column for reference. Many tests are run here, so values near 0.05 are not findings.

## Fig 4a and Fig 3a. Slowdowns, trend initialized from year t+1: each model against logistic regression on SIE

| model | median AUROC | mean difference from SIE | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| SIE | 0.612 | reference | | | | |
| Arctic SST index | 0.620 | -0.018 | -0.019 | 2 of 9 | 0.307 | 0.359 |
| Niño 3.4 | 0.572 | -0.081 | -0.110 | 2 of 9 | 0.022 | 0.039 |
| IPO | 0.567 | -0.081 | -0.096 | 2 of 9 | 0.012 | 0.027 |
| AMO | 0.526 | -0.105 | -0.098 | 0 of 9 | 0.001 | 0.004 |
| SIE and Arctic SST index | 0.621 | +0.007 | +0.009 | 7 of 9 | 0.140 | 0.203 |
| SIE and Niño 3.4 | 0.618 | +0.002 | +0.002 | 5 of 9 | 0.633 | 0.652 |
| SIE and IPO | 0.619 | +0.002 | +0.004 | 5 of 9 | 0.615 | 0.652 |
| SIE and AMO | 0.610 | +0.000 | -0.000 | 4 of 9 | 0.909 | 1.000 |
| CNN, JJA SST map | 0.624 | -0.029 | -0.019 | 3 of 9 | 0.048 | 0.129 |

## Fig 3a and Fig S9a. Slowdowns, trend initialized from year t: each model against logistic regression on SIE

| model | median AUROC | mean difference from SIE | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| SIE | 0.765 | reference | | | | |
| Arctic SST index | 0.696 | -0.082 | -0.093 | 0 of 9 | 0.001 | 0.004 |
| Niño 3.4 | 0.576 | -0.207 | -0.202 | 0 of 9 | 0.000 | 0.004 |
| IPO | 0.584 | -0.199 | -0.203 | 0 of 9 | 0.000 | 0.004 |
| AMO | 0.512 | -0.257 | -0.265 | 0 of 9 | 0.000 | 0.004 |
| SIE and Arctic SST index | 0.760 | +0.002 | +0.001 | 5 of 9 | 0.315 | 0.570 |
| SIE and Niño 3.4 | 0.773 | +0.001 | +0.003 | 5 of 9 | 0.550 | 0.652 |
| SIE and IPO | 0.776 | +0.001 | +0.001 | 5 of 9 | 0.770 | 0.820 |
| SIE and AMO | 0.768 | +0.000 | +0.001 | 6 of 9 | 0.808 | 0.652 |
| CNN, JJA SST map | 0.724 | -0.055 | -0.052 | 0 of 9 | 0.000 | 0.004 |

## Fig S8. CNN configurations, trend initialized from year t+1

| model | median AUROC | mean difference from logistic regression on SIE | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| CNN, JJA SST map, trained on the slowdown label | 0.624 | -0.029 | -0.019 | 3 of 9 | 0.048 | 0.129 |
| CNN, JJA SST map, trained to predict the trend | 0.619 | +0.014 | +0.007 | 5 of 9 | 0.118 | 0.250 |

45 CNNs trained to predict the trend were found (45 when the run is complete).

## Fig S10. Linear regression of the trend: variance explained by SIE and by each SST index

| trend length | input | measure | median over splits | mean | median | splits where it is positive | p (t-test, against zero) | p (Wilcoxon) |
|---|---|---|---|---|---|---|---|---|
| 10 yr | SIE | R² of the regression on SIE alone | 0.075 | +0.071 | +0.075 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | arctic | variance explained by arctic in the regression on SIE and arctic | 0.023 | +0.023 | +0.023 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | arctic | variance explained by SIE in the regression on SIE and arctic | 0.075 | +0.071 | +0.075 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | arctic | R² added to SIE alone (earlier measure) | 0.003 | +0.004 | +0.003 | 7 of 9 | 0.014 | 0.020 |
| 10 yr | nino34 | variance explained by nino34 in the regression on SIE and nino34 | 0.009 | +0.009 | +0.009 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | nino34 | variance explained by SIE in the regression on SIE and nino34 | 0.077 | +0.072 | +0.077 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | nino34 | R² added to SIE alone (earlier measure) | 0.005 | +0.005 | +0.005 | 8 of 9 | 0.012 | 0.012 |
| 10 yr | ipo | variance explained by ipo in the regression on SIE and ipo | 0.007 | +0.007 | +0.007 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | ipo | variance explained by SIE in the regression on SIE and ipo | 0.077 | +0.072 | +0.077 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | ipo | R² added to SIE alone (earlier measure) | 0.002 | +0.003 | +0.002 | 7 of 9 | 0.023 | 0.020 |
| 10 yr | amo | variance explained by amo in the regression on SIE and amo | 0.010 | +0.007 | +0.010 | 7 of 9 | 0.016 | 0.027 |
| 10 yr | amo | variance explained by SIE in the regression on SIE and amo | 0.078 | +0.072 | +0.078 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | amo | R² added to SIE alone (earlier measure) | 0.008 | +0.007 | +0.008 | 8 of 9 | 0.016 | 0.020 |
| 10 yr | all | R² of one regression on SIE and all four indices | 0.099 | +0.084 | +0.099 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | sie | variance explained by sie in the regression on SIE and all four indices | 0.074 | +0.071 | +0.074 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | arctic | variance explained by arctic in the regression on SIE and all four indices | 0.023 | +0.022 | +0.023 | 9 of 9 | 0.000 | 0.004 |
| 10 yr | nino34 | variance explained by nino34 in the regression on SIE and all four indices | 0.005 | +0.007 | +0.005 | 9 of 9 | 0.001 | 0.004 |
| 10 yr | ipo | variance explained by ipo in the regression on SIE and all four indices | -0.000 | -0.002 | -0.000 | 4 of 9 | 0.320 | 0.570 |
| 10 yr | amo | variance explained by amo in the regression on SIE and all four indices | 0.009 | +0.007 | +0.009 | 7 of 9 | 0.012 | 0.027 |
| 5 yr | SIE | R² of the regression on SIE alone | 0.060 | +0.057 | +0.060 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | arctic | variance explained by arctic in the regression on SIE and arctic | 0.030 | +0.028 | +0.030 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | arctic | variance explained by SIE in the regression on SIE and arctic | 0.058 | +0.055 | +0.058 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | arctic | R² added to SIE alone (earlier measure) | 0.009 | +0.007 | +0.009 | 7 of 9 | 0.023 | 0.027 |
| 5 yr | nino34 | variance explained by nino34 in the regression on SIE and nino34 | 0.005 | +0.007 | +0.005 | 8 of 9 | 0.003 | 0.008 |
| 5 yr | nino34 | variance explained by SIE in the regression on SIE and nino34 | 0.061 | +0.058 | +0.061 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | nino34 | R² added to SIE alone (earlier measure) | 0.002 | +0.004 | +0.002 | 8 of 9 | 0.065 | 0.039 |
| 5 yr | ipo | variance explained by ipo in the regression on SIE and ipo | 0.006 | +0.007 | +0.006 | 9 of 9 | 0.001 | 0.004 |
| 5 yr | ipo | variance explained by SIE in the regression on SIE and ipo | 0.061 | +0.058 | +0.061 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | ipo | R² added to SIE alone (earlier measure) | 0.003 | +0.004 | +0.003 | 6 of 9 | 0.042 | 0.074 |
| 5 yr | amo | variance explained by amo in the regression on SIE and amo | 0.006 | +0.004 | +0.006 | 7 of 9 | 0.187 | 0.164 |
| 5 yr | amo | variance explained by SIE in the regression on SIE and amo | 0.061 | +0.058 | +0.061 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | amo | R² added to SIE alone (earlier measure) | 0.005 | +0.004 | +0.005 | 6 of 9 | 0.198 | 0.203 |
| 5 yr | all | R² of one regression on SIE and all four indices | 0.073 | +0.070 | +0.073 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | sie | variance explained by sie in the regression on SIE and all four indices | 0.058 | +0.055 | +0.058 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | arctic | variance explained by arctic in the regression on SIE and all four indices | 0.029 | +0.027 | +0.029 | 9 of 9 | 0.000 | 0.004 |
| 5 yr | nino34 | variance explained by nino34 in the regression on SIE and all four indices | 0.001 | +0.000 | +0.001 | 6 of 9 | 0.694 | 0.570 |
| 5 yr | ipo | variance explained by ipo in the regression on SIE and all four indices | 0.004 | +0.005 | +0.004 | 9 of 9 | 0.017 | 0.004 |
| 5 yr | amo | variance explained by amo in the regression on SIE and all four indices | 0.006 | +0.004 | +0.006 | 7 of 9 | 0.198 | 0.164 |
| 3 yr | SIE | R² of the regression on SIE alone | 0.040 | +0.040 | +0.040 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | arctic | variance explained by arctic in the regression on SIE and arctic | 0.017 | +0.018 | +0.017 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | arctic | variance explained by SIE in the regression on SIE and arctic | 0.039 | +0.039 | +0.039 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | arctic | R² added to SIE alone (earlier measure) | 0.006 | +0.003 | +0.006 | 7 of 9 | 0.312 | 0.203 |
| 3 yr | nino34 | variance explained by nino34 in the regression on SIE and nino34 | 0.019 | +0.013 | +0.019 | 7 of 9 | 0.027 | 0.027 |
| 3 yr | nino34 | variance explained by SIE in the regression on SIE and nino34 | 0.040 | +0.040 | +0.040 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | nino34 | R² added to SIE alone (earlier measure) | 0.014 | +0.009 | +0.014 | 7 of 9 | 0.120 | 0.203 |
| 3 yr | ipo | variance explained by ipo in the regression on SIE and ipo | 0.016 | +0.011 | +0.016 | 8 of 9 | 0.018 | 0.027 |
| 3 yr | ipo | variance explained by SIE in the regression on SIE and ipo | 0.040 | +0.040 | +0.040 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | ipo | R² added to SIE alone (earlier measure) | 0.012 | +0.006 | +0.012 | 8 of 9 | 0.169 | 0.129 |
| 3 yr | amo | variance explained by amo in the regression on SIE and amo | 0.001 | +0.001 | +0.001 | 5 of 9 | 0.705 | 0.734 |
| 3 yr | amo | variance explained by SIE in the regression on SIE and amo | 0.040 | +0.040 | +0.040 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | amo | R² added to SIE alone (earlier measure) | 0.001 | +0.001 | +0.001 | 5 of 9 | 0.755 | 0.734 |
| 3 yr | all | R² of one regression on SIE and all four indices | 0.056 | +0.051 | +0.056 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | sie | variance explained by sie in the regression on SIE and all four indices | 0.039 | +0.038 | +0.039 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | arctic | variance explained by arctic in the regression on SIE and all four indices | 0.015 | +0.016 | +0.015 | 9 of 9 | 0.000 | 0.004 |
| 3 yr | nino34 | variance explained by nino34 in the regression on SIE and all four indices | 0.021 | +0.012 | +0.021 | 7 of 9 | 0.066 | 0.074 |
| 3 yr | ipo | variance explained by ipo in the regression on SIE and all four indices | -0.006 | -0.009 | -0.006 | 1 of 9 | 0.002 | 0.008 |
| 3 yr | amo | variance explained by amo in the regression on SIE and all four indices | 0.001 | +0.001 | +0.001 | 6 of 9 | 0.448 | 0.496 |

## Fig S11. Trend length: each input against SIE alone

| target | trend length | model | median AUROC | mean difference from SIE | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |
|---|---|---|---|---|---|---|---|---|
| slowdown | 10 yr | Arctic SST index | 0.620 | -0.018 | -0.019 | 2 of 9 | 0.307 | 0.359 |
| slowdown | 10 yr | Niño 3.4 | 0.572 | -0.081 | -0.110 | 2 of 9 | 0.022 | 0.039 |
| slowdown | 10 yr | IPO | 0.567 | -0.081 | -0.096 | 2 of 9 | 0.012 | 0.027 |
| slowdown | 10 yr | AMO | 0.526 | -0.105 | -0.098 | 0 of 9 | 0.001 | 0.004 |
| slowdown | 10 yr | SIE and IPO | 0.619 | +0.002 | +0.004 | 5 of 9 | 0.615 | 0.652 |
| slowdown | 5 yr | Arctic SST index | 0.604 | -0.033 | -0.020 | 2 of 9 | 0.071 | 0.098 |
| slowdown | 5 yr | Niño 3.4 | 0.580 | -0.068 | -0.075 | 0 of 9 | 0.001 | 0.004 |
| slowdown | 5 yr | IPO | 0.572 | -0.079 | -0.075 | 0 of 9 | 0.001 | 0.004 |
| slowdown | 5 yr | AMO | 0.558 | -0.092 | -0.111 | 0 of 9 | 0.000 | 0.004 |
| slowdown | 5 yr | SIE and IPO | 0.629 | +0.005 | +0.006 | 6 of 9 | 0.341 | 0.426 |
| slowdown | 3 yr | Arctic SST index | 0.592 | -0.040 | -0.029 | 1 of 9 | 0.032 | 0.020 |
| slowdown | 3 yr | Niño 3.4 | 0.576 | -0.067 | -0.056 | 1 of 9 | 0.017 | 0.039 |
| slowdown | 3 yr | IPO | 0.571 | -0.070 | -0.063 | 1 of 9 | 0.014 | 0.012 |
| slowdown | 3 yr | AMO | 0.516 | -0.108 | -0.122 | 0 of 9 | 0.003 | 0.004 |
| slowdown | 3 yr | SIE and IPO | 0.645 | +0.006 | +0.010 | 7 of 9 | 0.319 | 0.250 |

## Logistic regressions with the same class weights as the CNN (extra factor of 1.5 on slowdowns)

| model | median AUROC, balanced weights | median AUROC, with the factor of 1.5 | mean difference | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |
|---|---|---|---|---|---|---|---|
| SIE | 0.612 | 0.612 | +0.000 | +0.000 | 0 of 9 | nan | 1.000 |
| Arctic SST index | 0.620 | 0.620 | +0.000 | +0.000 | 0 of 9 | nan | 1.000 |
| Niño 3.4 | 0.572 | 0.572 | +0.000 | +0.000 | 0 of 9 | nan | 1.000 |
| IPO | 0.567 | 0.567 | +0.000 | +0.000 | 0 of 9 | nan | 1.000 |
| AMO | 0.526 | 0.526 | +0.000 | +0.000 | 0 of 9 | nan | 1.000 |
| SIE and Arctic SST index | 0.621 | 0.621 | -0.000 | -0.000 | 3 of 9 | 0.823 | 0.641 |
| SIE and Niño 3.4 | 0.618 | 0.618 | -0.000 | -0.000 | 3 of 9 | 0.616 | 0.617 |
| SIE and IPO | 0.619 | 0.618 | -0.000 | -0.000 | 3 of 9 | 0.633 | 0.441 |
| SIE and AMO | 0.610 | 0.611 | -0.000 | -0.000 | 4 of 9 | 0.534 | 0.570 |

CNN against the logistic regression on SIE with the factor of 1.5:

| -0.029 | -0.019 | 3 of 9 | 0.048 | 0.129 |

## Fig 4b and Fig S9b. Region of the SST map set to zero (median over the five seeds of each split)

| CNN trained on | region set to zero | mean change in AUROC | median change | splits where AUROC rises | p (t-test, against zero) | p (Wilcoxon) |
|---|---|---|---|---|---|---|
| trend from year t | arctic | -0.092 | -0.102 | 0 of 9 | 0.000 | 0.004 |
| trend from year t | north_pacific | -0.004 | -0.005 | 3 of 9 | 0.071 | 0.098 |
| trend from year t | tropical_pacific | +0.006 | +0.002 | 7 of 9 | 0.179 | 0.129 |
| trend from year t | north_atlantic | -0.002 | -0.001 | 4 of 9 | 0.516 | 0.820 |
| trend from year t | not_arctic | +0.008 | +0.009 | 5 of 9 | 0.365 | 0.496 |
| trend from year t+1 | arctic | -0.045 | -0.055 | 1 of 9 | 0.003 | 0.008 |
| trend from year t+1 | north_pacific | +0.005 | +0.004 | 7 of 9 | 0.152 | 0.250 |
| trend from year t+1 | tropical_pacific | -0.001 | -0.003 | 3 of 9 | 0.763 | 0.570 |
| trend from year t+1 | north_atlantic | -0.010 | -0.005 | 3 of 9 | 0.128 | 0.164 |
| trend from year t+1 | not_arctic | +0.025 | +0.016 | 6 of 9 | 0.145 | 0.250 |
