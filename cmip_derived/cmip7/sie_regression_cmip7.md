# Extent in the starting year against the 10-year trend that follows, cmip7

September, starting years from 1970. Forced response is the member mean. Test values hold out whole members (5 folds, median). Expected R² comes from lag-one persistence alone. CESM2-LE for comparison: R² 0.276, 0.075, 0.040 and AUROC 0.77, 0.61.

| model | members | starting years | lag-one correlation | window starts | R², all | R², test | R², expected | AUROC, test | AUROC, all | slowdown share | main figure |
|---|---|---|---|---|---|---|---|---|---|---|---|
| MRI-ESM3-4 | 4 | 1970 to 2004 | 0.37 | 0 yr after | 0.355 | 0.347 | 0.286 | 0.89 | 0.86 | 0.16 | no, under 10 members |
| MRI-ESM3-4 | 4 | 1970 to 2004 | 0.37 | 1 yr after | 0.101 | 0.096 | 0.040 | 0.60 | 0.67 | 0.16 | no, under 10 members |
| MRI-ESM3-4 | 4 | 1970 to 2004 | 0.37 | 2 yr after | 0.055 | 0.040 | 0.005 | 0.65 | 0.65 | 0.17 | no, under 10 members |
| UKCM2-0-LL | 21 | 1970 to 2004 | 0.63 | 0 yr after | 0.218 | 0.250 | 0.347 | 0.73 | 0.72 | 0.17 | yes |
| UKCM2-0-LL | 21 | 1970 to 2004 | 0.63 | 1 yr after | 0.080 | 0.109 | 0.138 | 0.66 | 0.64 | 0.18 | yes |
| UKCM2-0-LL | 21 | 1970 to 2004 | 0.63 | 2 yr after | 0.044 | 0.057 | 0.055 | 0.63 | 0.59 | 0.17 | yes |
