# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w3_s1_group_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.259; random-at-prevalence F1 95th pct = 0.213.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.259 | 0.149 | 0.500 | 0.149 | 0.000 | 0.25–0.31 |
| random_prevalence | 0.149 | 0.149 | 0.500 | 0.741 | 0.000 | 0.14–0.18 |
| year_climatology | 0.110 | 0.166 | 0.537 | 0.755 | -0.031 | 0.05–0.21 |
| logit_sie_anom | 0.447 | 0.459 | 0.817 | 0.833 | 0.351 | 0.36–0.50 |
| logit_arctic_sst | 0.261 | 0.221 | 0.652 | 0.767 | 0.127 | 0.17–0.31 |
| logit_indices | 0.268 | 0.222 | 0.648 | 0.769 | 0.147 | 0.17–0.31 |
| logit_sie_arctic | 0.458 | 0.458 | 0.815 | 0.833 | 0.362 | 0.37–0.50 |
| logit_sie_year | 0.430 | 0.437 | 0.797 | 0.825 | 0.330 | 0.36–0.49 |
| logit_all_scalars | 0.434 | 0.437 | 0.796 | 0.831 | 0.335 | 0.37–0.50 |
| cnn_median | 0.363 | 0.299 | 0.693 | 0.731 | 0.233 | 0.28–0.41 |
| cnn_run0 | 0.382 | 0.299 | 0.681 | 0.741 | 0.244 | 0.28–0.42 |
| cnn_run1 | 0.359 | 0.258 | 0.695 | 0.720 | 0.212 | 0.29–0.41 |
| cnn_run2 | 0.352 | 0.301 | 0.712 | 0.741 | 0.217 | 0.24–0.44 |
| cnn_run3 | 0.348 | 0.294 | 0.716 | 0.731 | 0.208 | 0.27–0.43 |
| cnn_run4 | 0.369 | 0.299 | 0.714 | 0.731 | 0.238 | 0.28–0.43 |
