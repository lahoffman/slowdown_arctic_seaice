# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.291; random-at-prevalence F1 95th pct = 0.242.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.291 | 0.170 | 0.500 | 0.170 | 0.000 | 0.26–0.38 |
| random_prevalence | 0.168 | 0.170 | 0.500 | 0.711 | 0.000 | 0.15–0.24 |
| year_climatology | 0.160 | 0.187 | 0.502 | 0.703 | -0.025 | 0.09–0.28 |
| logit_sie_anom | 0.275 | 0.300 | 0.653 | 0.750 | 0.146 | 0.22–0.39 |
| logit_arctic_sst | 0.242 | 0.226 | 0.604 | 0.735 | 0.077 | 0.15–0.32 |
| logit_nino34 | 0.234 | 0.221 | 0.556 | 0.728 | 0.069 | 0.20–0.29 |
| logit_ipo | 0.219 | 0.216 | 0.543 | 0.730 | 0.048 | 0.19–0.31 |
| logit_amo | 0.200 | 0.212 | 0.538 | 0.718 | 0.032 | 0.15–0.31 |
| logit_pacific | 0.221 | 0.214 | 0.549 | 0.728 | 0.048 | 0.19–0.27 |
| logit_indices | 0.254 | 0.232 | 0.602 | 0.738 | 0.086 | 0.15–0.34 |
| logit_sie_arctic | 0.280 | 0.305 | 0.652 | 0.752 | 0.173 | 0.24–0.39 |
| logit_sie_nino34 | 0.319 | 0.295 | 0.658 | 0.745 | 0.189 | 0.23–0.39 |
| logit_sie_ipo | 0.316 | 0.299 | 0.660 | 0.743 | 0.177 | 0.23–0.38 |
| logit_sie_amo | 0.284 | 0.297 | 0.649 | 0.760 | 0.153 | 0.26–0.41 |
| logit_sie_pacific | 0.298 | 0.299 | 0.656 | 0.750 | 0.179 | 0.24–0.39 |
| logit_sie_year | 0.312 | 0.290 | 0.638 | 0.755 | 0.166 | 0.23–0.40 |
| logit_all_scalars | 0.293 | 0.284 | 0.643 | 0.748 | 0.135 | 0.22–0.36 |
| logit_siv | 0.275 | 0.291 | 0.628 | 0.762 | 0.133 | 0.22–0.40 |
| logit_sie_siv | 0.288 | 0.302 | 0.662 | 0.765 | 0.147 | 0.23–0.39 |
| logit_sie_siv_pacific | 0.301 | 0.309 | 0.662 | 0.765 | 0.149 | 0.21–0.41 |
