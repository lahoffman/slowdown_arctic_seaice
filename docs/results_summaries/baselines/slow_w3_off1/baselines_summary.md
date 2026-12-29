# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w3_s1_group_off1_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.280; random-at-prevalence F1 95th pct = 0.234.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.280 | 0.163 | 0.500 | 0.163 | 0.000 | 0.26–0.34 |
| random_prevalence | 0.162 | 0.163 | 0.500 | 0.725 | 0.000 | 0.15–0.20 |
| year_climatology | 0.122 | 0.169 | 0.509 | 0.715 | -0.046 | 0.06–0.22 |
| logit_sie_anom | 0.281 | 0.266 | 0.640 | 0.752 | 0.129 | 0.13–0.33 |
| logit_arctic_sst | 0.199 | 0.215 | 0.584 | 0.730 | 0.037 | 0.15–0.31 |
| logit_nino34 | 0.228 | 0.203 | 0.578 | 0.745 | 0.075 | 0.17–0.29 |
| logit_ipo | 0.237 | 0.198 | 0.571 | 0.743 | 0.083 | 0.18–0.28 |
| logit_amo | 0.187 | 0.191 | 0.519 | 0.718 | 0.017 | 0.12–0.25 |
| logit_pacific | 0.235 | 0.202 | 0.570 | 0.745 | 0.078 | 0.17–0.28 |
| logit_indices | 0.256 | 0.223 | 0.595 | 0.752 | 0.110 | 0.12–0.34 |
| logit_sie_arctic | 0.288 | 0.272 | 0.642 | 0.757 | 0.143 | 0.13–0.36 |
| logit_sie_nino34 | 0.309 | 0.275 | 0.651 | 0.762 | 0.165 | 0.15–0.35 |
| logit_sie_ipo | 0.286 | 0.277 | 0.647 | 0.750 | 0.141 | 0.13–0.34 |
| logit_sie_amo | 0.280 | 0.269 | 0.633 | 0.757 | 0.125 | 0.13–0.35 |
| logit_sie_pacific | 0.312 | 0.275 | 0.651 | 0.760 | 0.174 | 0.15–0.35 |
| logit_sie_year | 0.286 | 0.248 | 0.618 | 0.748 | 0.109 | 0.13–0.30 |
| logit_all_scalars | 0.283 | 0.272 | 0.633 | 0.750 | 0.138 | 0.14–0.31 |
| logit_siv | 0.263 | 0.227 | 0.616 | 0.745 | 0.097 | 0.10–0.34 |
| logit_sie_siv | 0.265 | 0.264 | 0.636 | 0.748 | 0.147 | 0.12–0.34 |
| logit_sie_siv_pacific | 0.296 | 0.267 | 0.650 | 0.755 | 0.151 | 0.13–0.36 |
