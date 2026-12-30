| run | map input | scalar input | AUROC | AUPRC | F1 | AUROC, logistic on SIE |
|---|---|---|---|---|---|---|
| `cnn_sstmap_slowdown_dt0` | JJA SST, input year | -- | 0.72 | 0.39 | 0.37 | 0.77 |
| `cnn_sstmap-sie_slowdown_dt0_sie-frozen` | JJA SST, input year | SIE anomaly | 0.72 | 0.39 | 0.39 | 0.77 |
| `cnn_sstmap-sie_slowdown_dt0` | JJA SST, input year | SIE anomaly | pending | pending | pending | pending |
| `cnn_sstmap_slowdown_dt0_open-water-only` | JJA SST, input year, ice-covered cells zeroed | SIE anomaly | 0.69 | 0.35 | 0.34 | 0.77 |
| `cnn_sstmap_slowdown_dt1_input-year-before` | JJA SST, year before | SIE anomaly | 0.63 | 0.30 | 0.26 | 0.77 |
| `cnn_sstmap_slowdown_dt1` | JJA SST, input year | -- | 0.62 | 0.27 | 0.26 | 0.61 |
| `cnn_sstmap-sie_slowdown_dt1` | JJA SST, input year | SIE anomaly | 0.62 | 0.26 | 0.23 | 0.61 |
| `cnn_sstmap-sie_slowdown_dt1_south-of-50N` | JJA SST, input year, south of 50N only | SIE anomaly | 0.63 | 0.29 | 0.26 | 0.61 |
