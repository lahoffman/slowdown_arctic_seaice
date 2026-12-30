# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w3_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.294; random-at-prevalence F1 95th pct = 0.242.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.294 | 0.172 | 0.500 | 0.172 | 0.000 | 0.28–0.32 |
| random_prevalence | 0.172 | 0.172 | 0.500 | 0.714 | 0.000 | 0.16–0.19 |
| year_climatology | 0.171 | 0.184 | 0.527 | 0.710 | -0.004 | 0.14–0.24 |
| logit_sie_anom | 0.226 | 0.233 | 0.574 | 0.735 | 0.071 | 0.17–0.36 |
| logit_arctic_sst | 0.221 | 0.218 | 0.547 | 0.733 | 0.064 | 0.18–0.32 |
| logit_nino34 | 0.227 | 0.211 | 0.564 | 0.735 | 0.063 | 0.12–0.28 |
| logit_ipo | 0.200 | 0.200 | 0.580 | 0.730 | 0.045 | 0.12–0.29 |
| logit_amo | 0.194 | 0.194 | 0.526 | 0.718 | 0.033 | 0.15–0.25 |
| logit_pacific | 0.224 | 0.211 | 0.562 | 0.730 | 0.057 | 0.12–0.30 |
| logit_indices | 0.259 | 0.236 | 0.595 | 0.740 | 0.092 | 0.17–0.29 |
| logit_sie_arctic | 0.248 | 0.225 | 0.572 | 0.740 | 0.093 | 0.13–0.36 |
| logit_sie_nino34 | 0.239 | 0.233 | 0.614 | 0.738 | 0.086 | 0.14–0.33 |
| logit_sie_ipo | 0.243 | 0.234 | 0.601 | 0.735 | 0.083 | 0.17–0.31 |
| logit_sie_amo | 0.248 | 0.227 | 0.573 | 0.743 | 0.085 | 0.15–0.35 |
| logit_sie_pacific | 0.224 | 0.235 | 0.604 | 0.740 | 0.068 | 0.17–0.34 |
| logit_sie_year | 0.253 | 0.231 | 0.576 | 0.733 | 0.087 | 0.14–0.33 |
| logit_all_scalars | 0.244 | 0.246 | 0.600 | 0.745 | 0.096 | 0.17–0.33 |
| logit_siv | 0.220 | 0.221 | 0.569 | 0.720 | 0.074 | 0.12–0.29 |
| logit_sie_siv | 0.227 | 0.235 | 0.575 | 0.738 | 0.068 | 0.17–0.36 |
| logit_sie_siv_pacific | 0.230 | 0.236 | 0.606 | 0.735 | 0.072 | 0.17–0.35 |
