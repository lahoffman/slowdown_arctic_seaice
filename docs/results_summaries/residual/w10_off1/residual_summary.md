# Residual analysis — trend anomaly beyond the ice state (sie_anom)

Stage 1: trend anomaly ~ sie_anom at onset. Test R² median over 9 splits **0.075** (range 0.003–0.104); pooled fit R² 0.076.

Stage 2: residual ~ SST indices, test R² (median over splits). `onset` = JJA of the onset year; `conc` = mean over the 10 JJA seasons of the trend window.

| index set | R²(resid) onset | R²(resid) conc | ΔR² over SIE-only, onset | ΔR² over SIE-only, conc |
|---|---|---|---|---|
| arctic | -0.002 | +0.000 | +0.002 | +0.000 |
| nino34 | +0.004 | -0.000 | +0.005 | +0.001 |
| ipo | +0.001 | -0.004 | +0.003 | -0.000 |
| amo | +0.006 | -0.001 | +0.008 | +0.000 |
| pacific | +0.003 | +0.005 | +0.003 | +0.010 |
| indices | +0.006 | +0.004 | +0.006 | +0.005 |

Negative R² = the fitted index set predicts the test residual worse than its mean.

## With SEP sea-ice volume (step 8.5)

Stage-1 test R² (median): SIE 0.075, SEP volume alone 0.078, SIE + SEP volume **0.087**.

Stage 1: trend anomaly ~ sie_anom + siv_SEP at onset. Test R² median over 9 splits **0.087** (range 0.023–0.123); pooled fit R² 0.084.

Stage 2: residual ~ SST indices, test R² (median over splits). `onset` = JJA of the onset year; `conc` = mean over the 10 JJA seasons of the trend window.

| index set | R²(resid) onset | R²(resid) conc | ΔR² over SIE-only, onset | ΔR² over SIE-only, conc |
|---|---|---|---|---|
| arctic | -0.000 | -0.001 | +0.002 | +0.000 |
| nino34 | +0.004 | -0.003 | +0.005 | -0.001 |
| ipo | +0.000 | -0.003 | +0.002 | -0.000 |
| amo | +0.006 | -0.001 | +0.010 | +0.001 |
| pacific | +0.003 | +0.004 | +0.004 | +0.011 |
| indices | +0.006 | -0.002 | +0.007 | -0.001 |

Negative R² = the fitted index set predicts the test residual worse than its mean.

## SST field as PCs (poleward of 65°N excluded), ΔR² over the ice state (sie, siv)

| PCs | onset | concurrent (decade mean) |
|---|---|---|
| 10 | +0.005 | +0.013 |
| 20 | -0.000 | +0.004 |
