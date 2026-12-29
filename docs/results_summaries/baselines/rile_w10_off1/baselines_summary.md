# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.291; random-at-prevalence F1 95th pct = 0.242.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.291 | 0.170 | 0.500 | 0.170 | 0.000 | 0.26–0.38 |
| random_prevalence | 0.168 | 0.170 | 0.500 | 0.711 | 0.000 | 0.15–0.24 |
| year_climatology | 0.160 | 0.187 | 0.502 | 0.703 | -0.025 | 0.09–0.28 |
| logit_sie_anom | 0.275 | 0.300 | 0.653 | 0.750 | 0.146 | 0.22–0.39 |
| logit_arctic_sst | 0.260 | 0.225 | 0.602 | 0.738 | 0.112 | 0.18–0.31 |
| logit_nino34 | 0.237 | 0.223 | 0.559 | 0.735 | 0.072 | 0.21–0.31 |
| logit_ipo | 0.226 | 0.212 | 0.543 | 0.725 | 0.045 | 0.18–0.30 |
| logit_amo | 0.214 | 0.210 | 0.538 | 0.715 | 0.047 | 0.15–0.32 |
| logit_pacific | 0.226 | 0.213 | 0.548 | 0.728 | 0.071 | 0.22–0.29 |
| logit_indices | 0.219 | 0.231 | 0.602 | 0.733 | 0.070 | 0.16–0.32 |
| logit_sie_arctic | 0.289 | 0.306 | 0.652 | 0.750 | 0.163 | 0.24–0.39 |
| logit_sie_nino34 | 0.319 | 0.292 | 0.656 | 0.745 | 0.189 | 0.23–0.38 |
| logit_sie_ipo | 0.316 | 0.298 | 0.660 | 0.748 | 0.184 | 0.23–0.39 |
| logit_sie_amo | 0.281 | 0.301 | 0.652 | 0.750 | 0.153 | 0.26–0.41 |
| logit_sie_pacific | 0.318 | 0.296 | 0.654 | 0.743 | 0.184 | 0.25–0.39 |
| logit_sie_year | 0.312 | 0.290 | 0.638 | 0.755 | 0.166 | 0.23–0.40 |
| logit_all_scalars | 0.291 | 0.286 | 0.643 | 0.738 | 0.131 | 0.22–0.36 |
| logit_siv | 0.275 | 0.291 | 0.628 | 0.762 | 0.133 | 0.22–0.40 |
| logit_sie_siv | 0.288 | 0.302 | 0.662 | 0.765 | 0.147 | 0.23–0.39 |
| logit_sie_siv_pacific | 0.289 | 0.307 | 0.663 | 0.762 | 0.145 | 0.21–0.40 |
