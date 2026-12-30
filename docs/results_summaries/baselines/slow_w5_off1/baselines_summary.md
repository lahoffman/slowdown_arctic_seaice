# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w5_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.276; random-at-prevalence F1 95th pct = 0.230.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.276 | 0.160 | 0.500 | 0.160 | 0.000 | 0.26–0.35 |
| random_prevalence | 0.159 | 0.160 | 0.500 | 0.724 | 0.000 | 0.15–0.21 |
| year_climatology | 0.153 | 0.164 | 0.520 | 0.713 | -0.028 | 0.13–0.23 |
| logit_sie_anom | 0.311 | 0.273 | 0.638 | 0.775 | 0.161 | 0.17–0.39 |
| logit_arctic_sst | 0.265 | 0.249 | 0.604 | 0.745 | 0.116 | 0.16–0.31 |
| logit_nino34 | 0.183 | 0.205 | 0.580 | 0.723 | 0.013 | 0.12–0.28 |
| logit_ipo | 0.194 | 0.211 | 0.572 | 0.725 | 0.018 | 0.15–0.31 |
| logit_amo | 0.188 | 0.198 | 0.558 | 0.728 | 0.026 | 0.15–0.28 |
| logit_pacific | 0.202 | 0.205 | 0.581 | 0.740 | 0.048 | 0.12–0.31 |
| logit_indices | 0.254 | 0.251 | 0.597 | 0.748 | 0.108 | 0.22–0.33 |
| logit_sie_arctic | 0.308 | 0.282 | 0.632 | 0.767 | 0.158 | 0.17–0.38 |
| logit_sie_nino34 | 0.295 | 0.299 | 0.637 | 0.772 | 0.144 | 0.19–0.40 |
| logit_sie_ipo | 0.322 | 0.309 | 0.629 | 0.767 | 0.175 | 0.17–0.38 |
| logit_sie_amo | 0.298 | 0.260 | 0.635 | 0.767 | 0.152 | 0.17–0.41 |
| logit_sie_pacific | 0.290 | 0.290 | 0.638 | 0.775 | 0.137 | 0.18–0.39 |
| logit_sie_year | 0.291 | 0.267 | 0.629 | 0.757 | 0.126 | 0.19–0.35 |
| logit_all_scalars | 0.268 | 0.288 | 0.649 | 0.755 | 0.114 | 0.22–0.32 |
| logit_siv | 0.275 | 0.243 | 0.621 | 0.757 | 0.106 | 0.08–0.36 |
| logit_sie_siv | 0.310 | 0.277 | 0.640 | 0.770 | 0.163 | 0.16–0.38 |
| logit_sie_siv_pacific | 0.286 | 0.276 | 0.643 | 0.765 | 0.152 | 0.16–0.37 |
