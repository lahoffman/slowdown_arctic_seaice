# Thickness (MAR of onset year) as predictor — target w10_off1, label `slowdown`

Cells with ice: 8007; EOF variance first 5: [14.2  9.2  6.8  6.3  5. ] %. |corr(hi, trend)| max 0.19; |corr(hi, residual)| max 0.09.

| scalar set | test R² (median) | range | test AUROC (median) |
|---|---|---|---|
| SIE | 0.075 | 0.003–0.104 | 0.612 |
| SIE + pan vol | 0.088 | 0.022–0.112 | 0.645 |
| SIE + sectors | 0.092 | 0.026–0.118 | 0.638 |
| SIE + 5 PCs | 0.096 | 0.025–0.119 | 0.638 |
| SIE + 10 PCs | 0.098 | 0.026–0.116 | 0.640 |
| SIE + 20 PCs | 0.100 | 0.029–0.117 | 0.639 |
| sectors only | 0.069 | 0.013–0.101 | 0.615 |
| 20 PCs only | 0.079 | 0.010–0.108 | 0.629 |

Sector volume correlations with the residual (pooled):
- central: r = -0.063
- beaufort: r = -0.026
- chukchi_ess: r = -0.088
- laptev_kara: r = -0.061
- barents: r = -0.035
- caa_greenland: r = +0.012
