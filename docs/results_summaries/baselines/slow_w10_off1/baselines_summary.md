# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.305; random-at-prevalence F1 95th pct = 0.247.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.305 | 0.180 | 0.500 | 0.180 | 0.000 | 0.17–0.36 |
| random_prevalence | 0.179 | 0.180 | 0.500 | 0.711 | 0.000 | 0.09–0.22 |
| year_climatology | 0.155 | 0.186 | 0.505 | 0.723 | 0.001 | 0.12–0.23 |
| logit_sie_anom | 0.260 | 0.272 | 0.612 | 0.740 | 0.095 | 0.10–0.41 |
| logit_arctic_sst | 0.261 | 0.248 | 0.602 | 0.743 | 0.109 | 0.10–0.38 |
| logit_nino34 | 0.200 | 0.194 | 0.571 | 0.710 | 0.018 | 0.13–0.28 |
| logit_ipo | 0.207 | 0.202 | 0.563 | 0.723 | 0.041 | 0.16–0.30 |
| logit_amo | 0.193 | 0.189 | 0.525 | 0.705 | 0.015 | 0.09–0.21 |
| logit_pacific | 0.175 | 0.200 | 0.546 | 0.718 | 0.005 | 0.16–0.31 |
| logit_indices | 0.255 | 0.247 | 0.607 | 0.748 | 0.085 | 0.19–0.35 |
| logit_sie_arctic | 0.304 | 0.286 | 0.623 | 0.760 | 0.163 | 0.12–0.43 |
| logit_sie_nino34 | 0.255 | 0.270 | 0.620 | 0.738 | 0.096 | 0.15–0.45 |
| logit_sie_ipo | 0.254 | 0.273 | 0.620 | 0.743 | 0.093 | 0.12–0.45 |
| logit_sie_amo | 0.280 | 0.277 | 0.610 | 0.743 | 0.123 | 0.14–0.43 |
| logit_sie_pacific | 0.259 | 0.268 | 0.619 | 0.743 | 0.104 | 0.12–0.45 |
| logit_sie_year | 0.282 | 0.250 | 0.594 | 0.750 | 0.118 | 0.12–0.36 |
| logit_all_scalars | 0.267 | 0.256 | 0.618 | 0.750 | 0.125 | 0.16–0.38 |
| logit_siv | 0.312 | 0.302 | 0.651 | 0.750 | 0.144 | 0.13–0.34 |
| logit_sie_siv | 0.290 | 0.285 | 0.639 | 0.745 | 0.136 | 0.14–0.37 |
| logit_sie_siv_pacific | 0.288 | 0.289 | 0.633 | 0.748 | 0.139 | 0.18–0.37 |
