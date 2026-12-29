# Interannual sanity checks (CESM2-LE, onsets/years 1990–2030)

## 1. Year-to-year Pacific → September SIE link

| index | per-member corr median | 10–90 % across members | members with r > 0 | 30-yr running corr range (median member) |
|---|---|---|---|---|
| nino34 | -0.107 | -0.26 … +0.08 | 23/100 | -0.12 … -0.09 |
| ipo | -0.157 | -0.31 … +0.04 | 16/100 | -0.16 … -0.12 |
| arctic | -0.588 | -0.74 … -0.33 | 0/100 | -0.60 … -0.57 |
| amo | -0.016 | -0.24 … +0.21 | 46/100 | -0.03 … +0.02 |

Year-ahead regression, test R² of SIE(t) (median over 9 member-block splits):

- persistence: **0.200**
- persistence+nino34: **0.215** (Δ +0.015)
- persistence+ipo: **0.226** (Δ +0.026)
- persistence+pacific: **0.229** (Δ +0.029)
- persistence+arctic: **0.423** (Δ +0.223)

## 2. Onset year inside vs outside the trend window

Test R² of the 10-yr group-relative trend anomaly regressed on SIE anomaly(t):

- window t+0 … t+9: **0.276** (range 0.203–0.340)
- window t+1 … t+10: **0.075** (range 0.004–0.101)
- window t+2 … t+11: **0.040** (range 0.003–0.049)

The drop from offset 0 to offset 1 is the share of the ice-state skill that is the onset value sitting at the start of the fitted window (arithmetic), the remainder is memory.
