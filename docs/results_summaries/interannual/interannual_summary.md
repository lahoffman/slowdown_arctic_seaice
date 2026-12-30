# Interannual sanity checks (CESM2-LE, onsets/years 1990–2030)

## 1. Year-to-year Pacific → September SIE link

| index | per-member corr median | 10–90 % across members | members with r > 0 | 30-yr running corr range (median member) |
|---|---|---|---|---|
| nino34 | -0.099 | -0.27 … +0.08 | 23/100 | -0.12 … -0.08 |
| ipo | -0.147 | -0.32 … +0.04 | 17/100 | -0.16 … -0.12 |
| arctic | -0.590 | -0.74 … -0.37 | 0/100 | -0.61 … -0.57 |
| amo | -0.008 | -0.23 … +0.22 | 48/100 | -0.02 … +0.01 |

Year-ahead regression, test R² of SIE(t) (median over 9 member-block splits):

- persistence: **0.200**
- persistence+nino34: **0.216** (Δ +0.016)
- persistence+ipo: **0.226** (Δ +0.026)
- persistence+pacific: **0.228** (Δ +0.029)
- persistence+arctic: **0.429** (Δ +0.229)

## 2. Onset year inside vs outside the trend window

Test R² of the 10-yr group-relative trend anomaly regressed on SIE anomaly(t):

- window t+0 … t+9: **0.276** (range 0.203–0.340)
- window t+1 … t+10: **0.075** (range 0.004–0.101)
- window t+2 … t+11: **0.040** (range 0.003–0.049)

The drop from offset 0 to offset 1 is the share of the ice-state skill that is the onset value sitting at the start of the fitted window (arithmetic), the remainder is memory.
