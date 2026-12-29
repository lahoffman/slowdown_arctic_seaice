# Baseline skill (test members, median across 9 splits)

Labels: `cesm2le_sie_slowdown_relative_SEP_w15_s1_group_1990-2100.nc`. Always-positive F1 (analytic, median) = 0.271; random-at-prevalence F1 95th pct = 0.221.

| model | F1 | AUPRC | AUROC | Accuracy | MCC | F1 range |
|---|---|---|---|---|---|---|
| always_positive | 0.271 | 0.157 | 0.500 | 0.157 | 0.000 | 0.19–0.34 |
| random_prevalence | 0.158 | 0.157 | 0.500 | 0.735 | 0.000 | 0.10–0.20 |
| year_climatology | 0.156 | 0.164 | 0.552 | 0.725 | 0.000 | 0.08–0.18 |
| logit_sie_anom | 0.403 | 0.391 | 0.744 | 0.814 | 0.292 | 0.19–0.45 |
| logit_arctic_sst | 0.331 | 0.264 | 0.670 | 0.771 | 0.195 | 0.12–0.37 |
| logit_indices | 0.326 | 0.303 | 0.693 | 0.773 | 0.191 | 0.15–0.39 |
| logit_sie_arctic | 0.411 | 0.399 | 0.750 | 0.810 | 0.280 | 0.18–0.47 |
| logit_sie_year | 0.390 | 0.390 | 0.765 | 0.814 | 0.297 | 0.19–0.44 |
| logit_all_scalars | 0.402 | 0.397 | 0.776 | 0.814 | 0.295 | 0.17–0.49 |
| cnn_median | 0.382 | 0.320 | 0.703 | 0.735 | 0.241 | 0.23–0.42 |
| cnn_run0 | 0.380 | 0.320 | 0.703 | 0.731 | 0.237 | 0.23–0.48 |
| cnn_run1 | 0.369 | 0.329 | 0.698 | 0.735 | 0.246 | 0.21–0.44 |
| cnn_run2 | 0.386 | 0.319 | 0.703 | 0.735 | 0.255 | 0.22–0.42 |
| cnn_run3 | 0.362 | 0.323 | 0.717 | 0.737 | 0.210 | 0.23–0.40 |
| cnn_run4 | 0.382 | 0.311 | 0.718 | 0.743 | 0.254 | 0.23–0.44 |
