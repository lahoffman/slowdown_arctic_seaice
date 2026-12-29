# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w5_s1_group_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.259; random-at-prevalence F1 95th pct = 0.212.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.259 | 0.149 | 0.500 | 0.149 | 0.000 | 0.24–0.33 |
| random_prevalence | 0.148 | 0.149 | 0.500 | 0.743 | 0.000 | 0.13–0.20 |
| year_climatology | 0.156 | 0.162 | 0.548 | 0.739 | 0.009 | 0.11–0.22 |
| logit_sie_anom | 0.442 | 0.454 | 0.798 | 0.822 | 0.340 | 0.36–0.60 |
| logit_arctic_sst | 0.284 | 0.279 | 0.662 | 0.775 | 0.146 | 0.24–0.34 |
| logit_indices | 0.298 | 0.284 | 0.667 | 0.771 | 0.167 | 0.21–0.37 |
| logit_sie_arctic | 0.426 | 0.447 | 0.795 | 0.818 | 0.323 | 0.36–0.57 |
| logit_sie_year | 0.428 | 0.434 | 0.779 | 0.822 | 0.319 | 0.34–0.55 |
| logit_all_scalars | 0.428 | 0.422 | 0.782 | 0.825 | 0.311 | 0.37–0.53 |
| cnn_median | 0.364 | 0.332 | 0.708 | 0.747 | 0.207 | 0.30–0.41 |
| cnn_run0 | 0.353 | 0.299 | 0.726 | 0.747 | 0.225 | 0.31–0.43 |
| cnn_run1 | 0.364 | 0.327 | 0.717 | 0.724 | 0.232 | 0.24–0.41 |
| cnn_run2 | 0.348 | 0.332 | 0.724 | 0.737 | 0.207 | 0.30–0.44 |
| cnn_run3 | 0.372 | 0.310 | 0.723 | 0.743 | 0.242 | 0.31–0.43 |
| cnn_run4 | 0.391 | 0.335 | 0.708 | 0.743 | 0.251 | 0.28–0.44 |
