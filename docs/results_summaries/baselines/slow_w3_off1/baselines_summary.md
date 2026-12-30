# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w3_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.280; random-at-prevalence F1 95th pct = 0.234.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.280 | 0.163 | 0.500 | 0.163 | 0.000 | 0.26–0.34 |
| random_prevalence | 0.162 | 0.163 | 0.500 | 0.725 | 0.000 | 0.15–0.20 |
| year_climatology | 0.122 | 0.169 | 0.509 | 0.715 | -0.046 | 0.06–0.22 |
| logit_sie_anom | 0.281 | 0.266 | 0.640 | 0.752 | 0.129 | 0.13–0.33 |
| logit_arctic_sst | 0.211 | 0.216 | 0.592 | 0.735 | 0.068 | 0.12–0.34 |
| logit_nino34 | 0.231 | 0.203 | 0.576 | 0.750 | 0.082 | 0.17–0.31 |
| logit_ipo | 0.241 | 0.197 | 0.571 | 0.745 | 0.090 | 0.17–0.27 |
| logit_amo | 0.168 | 0.188 | 0.516 | 0.720 | -0.004 | 0.11–0.25 |
| logit_pacific | 0.231 | 0.201 | 0.571 | 0.743 | 0.072 | 0.17–0.27 |
| logit_indices | 0.261 | 0.224 | 0.605 | 0.748 | 0.125 | 0.16–0.36 |
| logit_sie_arctic | 0.283 | 0.273 | 0.641 | 0.757 | 0.131 | 0.13–0.36 |
| logit_sie_nino34 | 0.321 | 0.275 | 0.650 | 0.757 | 0.158 | 0.15–0.35 |
| logit_sie_ipo | 0.290 | 0.276 | 0.645 | 0.755 | 0.143 | 0.13–0.34 |
| logit_sie_amo | 0.286 | 0.266 | 0.634 | 0.757 | 0.126 | 0.13–0.35 |
| logit_sie_pacific | 0.321 | 0.275 | 0.650 | 0.757 | 0.160 | 0.13–0.35 |
| logit_sie_year | 0.286 | 0.248 | 0.618 | 0.748 | 0.109 | 0.13–0.30 |
| logit_all_scalars | 0.274 | 0.271 | 0.636 | 0.752 | 0.122 | 0.15–0.33 |
| logit_siv | 0.263 | 0.227 | 0.616 | 0.745 | 0.097 | 0.10–0.34 |
| logit_sie_siv | 0.265 | 0.264 | 0.636 | 0.748 | 0.147 | 0.12–0.34 |
| logit_sie_siv_pacific | 0.292 | 0.266 | 0.648 | 0.750 | 0.142 | 0.11–0.37 |
