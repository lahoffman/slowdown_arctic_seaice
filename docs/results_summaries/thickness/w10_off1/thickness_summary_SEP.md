# Thickness (SEP of onset year) as predictor — target w10_off1, label `slowdown`

Cells with ice: 6898; EOF variance first 5: [16.  10.9  6.6  5.6  3.7] %. |corr(hi, trend)| max 0.21; |corr(hi, residual)| max 0.07.

| scalar set | test R² (median) | range | test AUROC (median) |
|---|---|---|---|
| SIE | 0.075 | 0.003–0.104 | 0.612 |
| SIE + pan vol | 0.087 | 0.023–0.123 | 0.639 |
| SIE + sectors | 0.088 | 0.027–0.136 | 0.643 |
| SIE + 5 PCs | 0.086 | 0.018–0.127 | 0.619 |
| SIE + 10 PCs | 0.087 | 0.019–0.132 | 0.630 |
| SIE + 20 PCs | 0.084 | 0.011–0.125 | 0.613 |
| sectors only | 0.075 | 0.027–0.141 | 0.640 |
| 20 PCs only | 0.066 | 0.004–0.128 | 0.599 |

Sector volume correlations with the residual (pooled):
- central: r = -0.049
- beaufort: r = -0.042
- chukchi_ess: r = -0.062
- laptev_kara: r = -0.053
- barents: r = -0.008
- caa_greenland: r = +0.009
