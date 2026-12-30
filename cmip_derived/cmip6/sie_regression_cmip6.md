# Extent in the starting year against the 10-year trend that follows, cmip6

September, starting years from 1970. Forced response is the member mean. Test values hold out whole members (5 folds, median). Expected R² comes from lag-one persistence alone. CESM2-LE for comparison: R² 0.276, 0.075, 0.040 and AUROC 0.77, 0.61.

| model | members | starting years | lag-one correlation | window starts | R², all | R², test | R², expected | AUROC, test | AUROC, all | slowdown share | main figure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ACCESS-CM2 | 10 | 1970 to 2004 | 0.52 | 0 yr after | 0.309 | 0.288 | 0.320 | 0.73 | 0.71 | 0.16 | yes |
| ACCESS-CM2 | 10 | 1970 to 2004 | 0.52 | 1 yr after | 0.126 | 0.056 | 0.087 | 0.57 | 0.62 | 0.16 | yes |
| ACCESS-CM2 | 10 | 1970 to 2003 | 0.52 | 2 yr after | 0.093 | 0.044 | 0.024 | 0.58 | 0.59 | 0.16 | yes |
| ACCESS-ESM1-5 | 40 | 1970 to 2004 | 0.43 | 0 yr after | 0.259 | 0.234 | 0.299 | 0.78 | 0.77 | 0.15 | yes |
| ACCESS-ESM1-5 | 40 | 1970 to 2004 | 0.43 | 1 yr after | 0.055 | 0.018 | 0.056 | 0.61 | 0.61 | 0.15 | yes |
| ACCESS-ESM1-5 | 40 | 1970 to 2003 | 0.43 | 2 yr after | 0.020 | 0.011 | 0.011 | 0.58 | 0.55 | 0.15 | yes |
| CanESM5 | 25 | 1970 to 2004 | 0.49 | 0 yr after | 0.254 | 0.259 | 0.313 | 0.76 | 0.77 | 0.15 | yes |
| CanESM5 | 25 | 1970 to 2004 | 0.49 | 1 yr after | 0.049 | 0.052 | 0.076 | 0.58 | 0.59 | 0.15 | yes |
| CanESM5 | 25 | 1970 to 2003 | 0.49 | 2 yr after | 0.017 | 0.021 | 0.019 | 0.59 | 0.53 | 0.15 | yes |
| IPSL-CM6A-LR | 33 | 1970 to 2004 | 0.66 | 0 yr after | 0.188 | 0.226 | 0.353 | 0.78 | 0.74 | 0.15 | yes |
| IPSL-CM6A-LR | 33 | 1970 to 2004 | 0.66 | 1 yr after | 0.057 | 0.083 | 0.155 | 0.67 | 0.64 | 0.15 | yes |
| IPSL-CM6A-LR | 33 | 1970 to 2003 | 0.66 | 2 yr after | 0.031 | 0.042 | 0.068 | 0.59 | 0.59 | 0.15 | yes |
| MIROC6 | 50 | 1970 to 2004 | 0.60 | 0 yr after | 0.286 | 0.274 | 0.340 | 0.79 | 0.78 | 0.16 | yes |
| MIROC6 | 50 | 1970 to 2004 | 0.60 | 1 yr after | 0.104 | 0.083 | 0.123 | 0.67 | 0.67 | 0.16 | yes |
| MIROC6 | 50 | 1970 to 2003 | 0.60 | 2 yr after | 0.048 | 0.028 | 0.044 | 0.64 | 0.63 | 0.16 | yes |
| MRI-ESM2-0 | 10 | 1970 to 2004 | 0.44 | 0 yr after | 0.247 | 0.281 | 0.301 | 0.81 | 0.79 | 0.16 | yes |
| MRI-ESM2-0 | 10 | 1970 to 2004 | 0.44 | 1 yr after | 0.038 | 0.071 | 0.059 | 0.60 | 0.62 | 0.16 | yes |
| MRI-ESM2-0 | 10 | 1970 to 2003 | 0.44 | 2 yr after | 0.020 | 0.024 | 0.012 | 0.59 | 0.63 | 0.16 | yes |
| CESM2-LE | 100 | 1990 to 2030 | 0.46 | 0 yr after | 0.285 | 0.276 | 0.305 | 0.76 | 0.77 | 0.16 | yes |
| CESM2-LE | 100 | 1990 to 2029 | 0.46 | 1 yr after | 0.076 | 0.083 | 0.065 | 0.62 | 0.63 | 0.16 | yes |
| CESM2-LE | 100 | 1990 to 2028 | 0.46 | 2 yr after | 0.038 | 0.043 | 0.014 | 0.59 | 0.59 | 0.16 | yes |
| UKCM2-0-LL | 21 | 1970 to 2004 | 0.63 | 0 yr after | 0.218 | 0.250 | 0.347 | 0.73 | 0.72 | 0.17 | yes |
| UKCM2-0-LL | 21 | 1970 to 2004 | 0.63 | 1 yr after | 0.080 | 0.109 | 0.138 | 0.66 | 0.64 | 0.18 | yes |
| UKCM2-0-LL | 21 | 1970 to 2004 | 0.63 | 2 yr after | 0.044 | 0.057 | 0.055 | 0.63 | 0.59 | 0.17 | yes |
