# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w3_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.294; random-at-prevalence F1 95th pct = 0.242.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.294 | 0.172 | 0.500 | 0.172 | 0.000 | 0.28–0.32 |
| random_prevalence | 0.172 | 0.172 | 0.500 | 0.714 | 0.000 | 0.16–0.19 |
| year_climatology | 0.171 | 0.184 | 0.527 | 0.710 | -0.004 | 0.14–0.24 |
| logit_sie_anom | 0.226 | 0.233 | 0.574 | 0.735 | 0.071 | 0.17–0.36 |
| logit_arctic_sst | 0.193 | 0.217 | 0.545 | 0.718 | 0.026 | 0.18–0.32 |
| logit_nino34 | 0.222 | 0.214 | 0.559 | 0.740 | 0.053 | 0.12–0.27 |
| logit_ipo | 0.207 | 0.197 | 0.578 | 0.733 | 0.047 | 0.15–0.30 |
| logit_amo | 0.190 | 0.191 | 0.523 | 0.713 | 0.028 | 0.15–0.25 |
| logit_pacific | 0.218 | 0.215 | 0.558 | 0.733 | 0.048 | 0.12–0.28 |
| logit_indices | 0.233 | 0.235 | 0.598 | 0.738 | 0.064 | 0.16–0.28 |
| logit_sie_arctic | 0.256 | 0.228 | 0.573 | 0.738 | 0.107 | 0.13–0.36 |
| logit_sie_nino34 | 0.219 | 0.236 | 0.613 | 0.735 | 0.058 | 0.16–0.32 |
| logit_sie_ipo | 0.224 | 0.233 | 0.598 | 0.735 | 0.072 | 0.17–0.31 |
| logit_sie_amo | 0.240 | 0.222 | 0.571 | 0.740 | 0.068 | 0.16–0.35 |
| logit_sie_pacific | 0.235 | 0.237 | 0.604 | 0.740 | 0.079 | 0.17–0.34 |
| logit_sie_year | 0.253 | 0.231 | 0.576 | 0.733 | 0.087 | 0.14–0.33 |
| logit_all_scalars | 0.261 | 0.247 | 0.600 | 0.740 | 0.107 | 0.17–0.34 |
| logit_siv | 0.220 | 0.221 | 0.569 | 0.720 | 0.074 | 0.12–0.29 |
| logit_sie_siv | 0.227 | 0.235 | 0.575 | 0.738 | 0.068 | 0.17–0.36 |
| logit_sie_siv_pacific | 0.221 | 0.237 | 0.605 | 0.738 | 0.061 | 0.17–0.34 |
