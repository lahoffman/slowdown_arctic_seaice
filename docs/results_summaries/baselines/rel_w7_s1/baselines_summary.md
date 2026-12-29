# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w7_s1_group_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.259; random-at-prevalence F1 95th pct = 0.213.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.259 | 0.149 | 0.500 | 0.149 | 0.000 | 0.21–0.29 |
| random_prevalence | 0.148 | 0.149 | 0.500 | 0.743 | 0.000 | 0.12–0.17 |
| year_climatology | 0.167 | 0.161 | 0.515 | 0.747 | 0.016 | 0.12–0.22 |
| logit_sie_anom | 0.457 | 0.433 | 0.769 | 0.827 | 0.350 | 0.24–0.53 |
| logit_arctic_sst | 0.273 | 0.275 | 0.680 | 0.780 | 0.144 | 0.14–0.35 |
| logit_indices | 0.275 | 0.288 | 0.683 | 0.780 | 0.150 | 0.16–0.39 |
| logit_sie_arctic | 0.449 | 0.433 | 0.770 | 0.831 | 0.354 | 0.24–0.50 |
| logit_sie_year | 0.425 | 0.424 | 0.766 | 0.824 | 0.327 | 0.26–0.52 |
| logit_all_scalars | 0.430 | 0.429 | 0.757 | 0.827 | 0.333 | 0.24–0.52 |
| cnn_median | 0.387 | 0.305 | 0.722 | 0.733 | 0.264 | 0.30–0.45 |
| cnn_run0 | 0.339 | 0.269 | 0.693 | 0.722 | 0.199 | 0.30–0.45 |
| cnn_run1 | 0.382 | 0.310 | 0.717 | 0.733 | 0.236 | 0.23–0.43 |
| cnn_run2 | 0.384 | 0.305 | 0.727 | 0.733 | 0.240 | 0.27–0.45 |
| cnn_run3 | 0.377 | 0.313 | 0.737 | 0.747 | 0.237 | 0.30–0.45 |
| cnn_run4 | 0.383 | 0.308 | 0.711 | 0.737 | 0.248 | 0.30–0.46 |
