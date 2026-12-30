# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w5_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.291; random-at-prevalence F1 95th pct = 0.243.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.291 | 0.170 | 0.500 | 0.170 | 0.000 | 0.26–0.32 |
| random_prevalence | 0.170 | 0.170 | 0.500 | 0.717 | 0.000 | 0.15–0.19 |
| year_climatology | 0.186 | 0.165 | 0.466 | 0.710 | 0.026 | 0.08–0.22 |
| logit_sie_anom | 0.266 | 0.246 | 0.615 | 0.738 | 0.106 | 0.11–0.32 |
| logit_arctic_sst | 0.243 | 0.231 | 0.598 | 0.745 | 0.082 | 0.20–0.37 |
| logit_nino34 | 0.205 | 0.189 | 0.533 | 0.718 | 0.029 | 0.14–0.24 |
| logit_ipo | 0.194 | 0.193 | 0.537 | 0.725 | 0.026 | 0.14–0.28 |
| logit_amo | 0.181 | 0.198 | 0.534 | 0.723 | 0.003 | 0.10–0.28 |
| logit_pacific | 0.206 | 0.194 | 0.535 | 0.718 | 0.038 | 0.12–0.28 |
| logit_indices | 0.231 | 0.238 | 0.593 | 0.745 | 0.094 | 0.20–0.34 |
| logit_sie_arctic | 0.270 | 0.252 | 0.627 | 0.743 | 0.118 | 0.18–0.37 |
| logit_sie_nino34 | 0.270 | 0.246 | 0.614 | 0.730 | 0.106 | 0.15–0.31 |
| logit_sie_ipo | 0.257 | 0.243 | 0.614 | 0.730 | 0.106 | 0.15–0.33 |
| logit_sie_amo | 0.271 | 0.243 | 0.602 | 0.743 | 0.117 | 0.15–0.36 |
| logit_sie_pacific | 0.276 | 0.240 | 0.615 | 0.728 | 0.110 | 0.15–0.33 |
| logit_sie_year | 0.244 | 0.225 | 0.571 | 0.735 | 0.090 | 0.16–0.28 |
| logit_all_scalars | 0.237 | 0.226 | 0.582 | 0.738 | 0.084 | 0.15–0.32 |
| logit_siv | 0.220 | 0.222 | 0.587 | 0.718 | 0.075 | 0.14–0.29 |
| logit_sie_siv | 0.254 | 0.243 | 0.615 | 0.730 | 0.092 | 0.11–0.34 |
| logit_sie_siv_pacific | 0.265 | 0.237 | 0.615 | 0.730 | 0.100 | 0.13–0.33 |
