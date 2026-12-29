# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w5_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.291; random-at-prevalence F1 95th pct = 0.243.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.291 | 0.170 | 0.500 | 0.170 | 0.000 | 0.26–0.32 |
| random_prevalence | 0.170 | 0.170 | 0.500 | 0.717 | 0.000 | 0.15–0.19 |
| year_climatology | 0.186 | 0.165 | 0.466 | 0.710 | 0.026 | 0.08–0.22 |
| logit_sie_anom | 0.266 | 0.246 | 0.615 | 0.738 | 0.106 | 0.11–0.32 |
| logit_arctic_sst | 0.226 | 0.240 | 0.609 | 0.740 | 0.071 | 0.19–0.32 |
| logit_nino34 | 0.208 | 0.193 | 0.530 | 0.715 | 0.036 | 0.12–0.26 |
| logit_ipo | 0.200 | 0.191 | 0.536 | 0.725 | 0.046 | 0.15–0.28 |
| logit_amo | 0.198 | 0.191 | 0.528 | 0.723 | 0.026 | 0.11–0.28 |
| logit_pacific | 0.214 | 0.192 | 0.532 | 0.725 | 0.048 | 0.12–0.28 |
| logit_indices | 0.215 | 0.240 | 0.609 | 0.743 | 0.063 | 0.16–0.30 |
| logit_sie_arctic | 0.268 | 0.252 | 0.628 | 0.745 | 0.115 | 0.21–0.40 |
| logit_sie_nino34 | 0.278 | 0.242 | 0.616 | 0.735 | 0.116 | 0.15–0.31 |
| logit_sie_ipo | 0.268 | 0.242 | 0.615 | 0.728 | 0.103 | 0.15–0.33 |
| logit_sie_amo | 0.268 | 0.243 | 0.602 | 0.743 | 0.117 | 0.15–0.35 |
| logit_sie_pacific | 0.268 | 0.238 | 0.617 | 0.728 | 0.107 | 0.17–0.30 |
| logit_sie_year | 0.244 | 0.225 | 0.571 | 0.735 | 0.090 | 0.16–0.28 |
| logit_all_scalars | 0.248 | 0.223 | 0.586 | 0.733 | 0.095 | 0.16–0.30 |
| logit_siv | 0.220 | 0.222 | 0.587 | 0.718 | 0.075 | 0.14–0.29 |
| logit_sie_siv | 0.254 | 0.243 | 0.615 | 0.730 | 0.092 | 0.11–0.34 |
| logit_sie_siv_pacific | 0.268 | 0.235 | 0.617 | 0.728 | 0.107 | 0.15–0.34 |
