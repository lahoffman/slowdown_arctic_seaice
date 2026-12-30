# Residual analysis — trend anomaly beyond the ice state (sie_anom)

Stage 1: trend anomaly ~ sie_anom at onset. Test R² median over 9 splits **0.060** (range 0.017–0.083); pooled fit R² 0.059.

Stage 2: residual ~ SST indices, test R² (median over splits). `onset` = JJA of the onset year; `conc` = mean over the 5 JJA seasons of the trend window.

| index set | R²(resid) onset | R²(resid) conc | ΔR² over SIE-only, onset | ΔR² over SIE-only, conc |
|---|---|---|---|---|
| arctic | +0.004 | +0.001 | +0.009 | +0.002 |
| nino34 | +0.001 | +0.012 | +0.002 | +0.014 |
| ipo | +0.003 | +0.004 | +0.003 | +0.004 |
| amo | +0.005 | +0.003 | +0.005 | +0.005 |
| pacific | +0.001 | +0.016 | +0.001 | +0.015 |
| indices | +0.006 | +0.017 | +0.010 | +0.016 |

Negative R² = the fitted index set predicts the test residual worse than its mean.

## With SEP sea-ice volume (step 8.5)

Stage-1 test R² (median): SIE 0.060, SEP volume alone 0.040, SIE + SEP volume **0.058**.

Stage 1: trend anomaly ~ sie_anom + siv_SEP at onset. Test R² median over 9 splits **0.058** (range 0.017–0.084); pooled fit R² 0.059.

Stage 2: residual ~ SST indices, test R² (median over splits). `onset` = JJA of the onset year; `conc` = mean over the 5 JJA seasons of the trend window.

| index set | R²(resid) onset | R²(resid) conc | ΔR² over SIE-only, onset | ΔR² over SIE-only, conc |
|---|---|---|---|---|
| arctic | +0.004 | +0.001 | +0.009 | +0.002 |
| nino34 | +0.001 | +0.013 | +0.003 | +0.014 |
| ipo | +0.003 | +0.004 | +0.003 | +0.004 |
| amo | +0.005 | +0.004 | +0.006 | +0.004 |
| pacific | +0.001 | +0.016 | +0.002 | +0.015 |
| indices | +0.006 | +0.017 | +0.011 | +0.017 |

Negative R² = the fitted index set predicts the test residual worse than its mean.

## SST field as PCs (poleward of 65°N excluded), ΔR² over the ice state (sie, siv)

| PCs | onset | concurrent (decade mean) |
|---|---|---|
| 10 | +0.007 | +0.035 |
| 20 | +0.005 | +0.031 |
