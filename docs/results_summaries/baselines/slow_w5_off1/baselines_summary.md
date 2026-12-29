# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w5_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.276; random-at-prevalence F1 95th pct = 0.230.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.276 | 0.160 | 0.500 | 0.160 | 0.000 | 0.26–0.35 |
| random_prevalence | 0.159 | 0.160 | 0.500 | 0.724 | 0.000 | 0.15–0.21 |
| year_climatology | 0.153 | 0.164 | 0.520 | 0.713 | -0.028 | 0.13–0.23 |
| logit_sie_anom | 0.311 | 0.273 | 0.638 | 0.775 | 0.161 | 0.17–0.39 |
| logit_arctic_sst | 0.270 | 0.233 | 0.610 | 0.745 | 0.110 | 0.17–0.32 |
| logit_nino34 | 0.195 | 0.210 | 0.571 | 0.723 | 0.036 | 0.14–0.28 |
| logit_ipo | 0.192 | 0.206 | 0.562 | 0.723 | 0.012 | 0.14–0.31 |
| logit_amo | 0.206 | 0.198 | 0.562 | 0.733 | 0.024 | 0.15–0.24 |
| logit_pacific | 0.202 | 0.207 | 0.573 | 0.733 | 0.038 | 0.12–0.29 |
| logit_indices | 0.237 | 0.246 | 0.589 | 0.743 | 0.090 | 0.20–0.31 |
| logit_sie_arctic | 0.310 | 0.278 | 0.635 | 0.770 | 0.166 | 0.17–0.36 |
| logit_sie_nino34 | 0.301 | 0.305 | 0.634 | 0.767 | 0.149 | 0.19–0.38 |
| logit_sie_ipo | 0.311 | 0.310 | 0.631 | 0.762 | 0.165 | 0.16–0.37 |
| logit_sie_amo | 0.302 | 0.258 | 0.636 | 0.765 | 0.148 | 0.17–0.42 |
| logit_sie_pacific | 0.284 | 0.290 | 0.637 | 0.765 | 0.128 | 0.20–0.40 |
| logit_sie_year | 0.291 | 0.267 | 0.629 | 0.757 | 0.126 | 0.19–0.35 |
| logit_all_scalars | 0.279 | 0.284 | 0.648 | 0.752 | 0.126 | 0.21–0.31 |
| logit_siv | 0.275 | 0.243 | 0.621 | 0.757 | 0.106 | 0.08–0.36 |
| logit_sie_siv | 0.310 | 0.277 | 0.640 | 0.770 | 0.163 | 0.16–0.38 |
| logit_sie_siv_pacific | 0.281 | 0.279 | 0.642 | 0.757 | 0.134 | 0.16–0.38 |
