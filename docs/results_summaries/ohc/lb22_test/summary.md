# LB22 with their predictor and our controls — OHC100 (cmip6, 50 members), member-block test scores (median over blocks)

Onsets 1990–2029, 10-yr windows. r_pred_state = corr(map-based prediction, target state at onset).


## target: GMT slowdown

| predictor | R² off0 | AUROC off0 | R² off1 | AUROC off1 | r(pred, state) |
|---|---|---|---|---|---|
| ohc_global | 0.252 | 0.761 | 0.043 | 0.598 | — |
| ohc_map_pc20 | 0.273 | 0.781 | 0.086 | 0.685 | -0.84 |
| ohc_map_pc20+state | 0.300 | 0.796 | 0.085 | 0.687 | -0.89 |
| state | 0.238 | 0.778 | 0.023 | 0.591 | — |

## target: SIE slowdown

| predictor | R² off0 | AUROC off0 | R² off1 | AUROC off1 | r(pred, state) |
|---|---|---|---|---|---|
| ohc_global | 0.046 | 0.630 | 0.033 | 0.621 | — |
| ohc_map_pc20 | 0.107 | 0.709 | 0.056 | 0.712 | -0.50 |
| ohc_map_pc20+state | 0.343 | 0.827 | 0.109 | 0.752 | -0.96 |
| state | 0.337 | 0.809 | 0.121 | 0.739 | — |

member-order check: matched r 0.88 vs mismatched -0.02.

