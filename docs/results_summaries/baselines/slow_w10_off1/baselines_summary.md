# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.305; random-at-prevalence F1 95th pct = 0.247.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.305 | 0.180 | 0.500 | 0.180 | 0.000 | 0.17–0.36 |
| random_prevalence | 0.179 | 0.180 | 0.500 | 0.711 | 0.000 | 0.09–0.22 |
| year_climatology | 0.155 | 0.186 | 0.505 | 0.723 | 0.001 | 0.12–0.23 |
| logit_sie_anom | 0.260 | 0.272 | 0.612 | 0.740 | 0.095 | 0.10–0.41 |
| logit_arctic_sst | 0.284 | 0.257 | 0.620 | 0.748 | 0.133 | 0.07–0.36 |
| logit_nino34 | 0.201 | 0.193 | 0.572 | 0.713 | 0.022 | 0.13–0.28 |
| logit_ipo | 0.197 | 0.203 | 0.567 | 0.733 | 0.050 | 0.17–0.29 |
| logit_amo | 0.188 | 0.186 | 0.526 | 0.710 | -0.004 | 0.13–0.23 |
| logit_pacific | 0.187 | 0.199 | 0.543 | 0.723 | 0.023 | 0.16–0.32 |
| logit_indices | 0.254 | 0.252 | 0.604 | 0.748 | 0.089 | 0.15–0.34 |
| logit_sie_arctic | 0.293 | 0.286 | 0.621 | 0.752 | 0.137 | 0.11–0.38 |
| logit_sie_nino34 | 0.255 | 0.269 | 0.618 | 0.740 | 0.096 | 0.12–0.44 |
| logit_sie_ipo | 0.252 | 0.273 | 0.619 | 0.748 | 0.101 | 0.12–0.46 |
| logit_sie_amo | 0.294 | 0.276 | 0.610 | 0.748 | 0.140 | 0.14–0.42 |
| logit_sie_pacific | 0.259 | 0.268 | 0.618 | 0.743 | 0.104 | 0.12–0.45 |
| logit_sie_year | 0.282 | 0.250 | 0.594 | 0.750 | 0.118 | 0.12–0.36 |
| logit_all_scalars | 0.263 | 0.258 | 0.624 | 0.748 | 0.101 | 0.16–0.35 |
| logit_siv | 0.312 | 0.302 | 0.651 | 0.750 | 0.144 | 0.13–0.34 |
| logit_sie_siv | 0.290 | 0.285 | 0.639 | 0.745 | 0.136 | 0.14–0.37 |
| logit_sie_siv_pacific | 0.275 | 0.288 | 0.633 | 0.750 | 0.125 | 0.18–0.37 |
