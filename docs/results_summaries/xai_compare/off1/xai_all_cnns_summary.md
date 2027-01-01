# Attribution methods and occlusion, all CNNs of `off1`

45 map files, 45 CNNs in xai_summary.md.

Median over CNNs (lowest to highest).

Share of ocean grid cells in each region: arctic 0.149, north_pacific 0.099, tropical_pacific 0.109, north_atlantic 0.058. Share of ocean area: arctic 0.04, north_pacific 0.11, tropical_pacific 0.16, north_atlantic 0.05.

## Signed composite over slowdowns, then the absolute value: mean per ocean grid cell in the region, relative to all ocean grid cells (1 = the same)

| | CNNs used | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|---|
| lrp_z | 45 | 1.34 (1.21 to 1.47) | 1.51 (1.41 to 1.62) | 1.29 (1.11 to 1.38) | 1.37 (1.20 to 1.55) |
| lrp_a2b1 | 45 | 1.61 (1.07 to 3.69) | 1.01 (0.50 to 1.62) | 0.83 (0.46 to 1.11) | 1.03 (0.52 to 1.20) |
| deep_taylor | 40 | 1.61 (1.41 to 2.21) | 1.51 (1.41 to 1.92) | 1.01 (0.64 to 1.20) | 1.20 (1.03 to 1.37) |
| input_x_gradient | 45 | 1.34 (1.21 to 1.47) | 1.51 (1.41 to 1.62) | 1.29 (1.11 to 1.38) | 1.37 (1.20 to 1.55) |

## Absolute relevance of each slowdown, then the mean over slowdowns: mean per ocean grid cell in the region, relative to all ocean grid cells (shown in the figure)

| | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|
| lrp_z | 1.09 (1.03 to 1.16) | 1.58 (1.47 to 1.67) | 1.38 (1.24 to 1.46) | 1.47 (1.38 to 1.58) |
| lrp_a2b1 | 1.47 (1.26 to 3.26) | 1.20 (0.55 to 1.52) | 0.90 (0.49 to 1.06) | 1.08 (0.59 to 1.33) |
| deep_taylor | 1.59 (1.43 to 2.20) | 1.56 (1.40 to 1.88) | 1.06 (0.68 to 1.21) | 1.25 (1.00 to 1.44) |
| input_x_gradient | 1.09 (1.03 to 1.16) | 1.58 (1.47 to 1.67) | 1.38 (1.24 to 1.46) | 1.47 (1.38 to 1.58) |

## Same, weighted by the area of each grid cell

| | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|
| lrp_z | 1.53 (1.43 to 1.64) | 1.47 (1.38 to 1.54) | 1.32 (1.21 to 1.39) | 1.33 (1.26 to 1.44) |
| lrp_a2b1 | 2.32 (1.77 to 3.10) | 1.28 (0.88 to 1.57) | 1.03 (0.79 to 1.16) | 1.16 (0.89 to 1.36) |
| deep_taylor | 2.50 (2.19 to 3.89) | 1.56 (1.40 to 2.08) | 1.14 (0.82 to 1.28) | 1.23 (1.01 to 1.41) |
| input_x_gradient | 1.53 (1.43 to 1.64) | 1.47 (1.38 to 1.54) | 1.32 (1.21 to 1.39) | 1.33 (1.26 to 1.44) |

## Same, weighted by the area of each grid cell (from the saved maps, which are capped at their 99th percentile)

| | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|
| lrp_z | 1.80 (1.59 to 2.01) | 1.43 (1.33 to 1.57) | 1.32 (1.18 to 1.43) | 1.27 (1.18 to 1.39) |
| lrp_a2b1 | 2.22 (1.78 to 2.75) | 1.29 (1.07 to 1.82) | 1.08 (0.90 to 1.22) | 1.14 (0.83 to 1.34) |
| deep_taylor | 2.23 (1.76 to 3.15) | 1.60 (1.44 to 2.15) | 1.18 (0.88 to 1.33) | 1.22 (1.02 to 1.45) |
| input_x_gradient | 1.80 (1.59 to 2.01) | 1.43 (1.33 to 1.57) | 1.32 (1.18 to 1.43) | 1.27 (1.18 to 1.39) |

## Check: per grid cell again, from the saved maps (should be close to the first table)

| | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|
| lrp_z | 1.26 (1.15 to 1.37) | 1.54 (1.43 to 1.67) | 1.34 (1.20 to 1.48) | 1.38 (1.28 to 1.54) |
| lrp_a2b1 | 1.56 (1.23 to 1.97) | 1.28 (0.97 to 1.79) | 1.00 (0.77 to 1.15) | 1.11 (0.79 to 1.35) |
| deep_taylor | 1.52 (1.29 to 2.01) | 1.66 (1.50 to 2.05) | 1.15 (0.79 to 1.31) | 1.30 (1.03 to 1.51) |
| input_x_gradient | 1.26 (1.15 to 1.37) | 1.54 (1.43 to 1.67) | 1.34 (1.20 to 1.48) | 1.38 (1.28 to 1.54) |

## Share of absolute relevance inside the region (summed over grid cells), and occlusion

| | CNNs used | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|---|
| lrp_z | 45 | 0.20 (0.18 to 0.22) | 0.15 (0.14 to 0.16) | 0.14 (0.12 to 0.15) | 0.08 (0.07 to 0.09) |
| lrp_a2b1 | 45 | 0.24 (0.16 to 0.55) | 0.10 (0.05 to 0.16) | 0.09 (0.05 to 0.12) | 0.06 (0.03 to 0.07) |
| deep_taylor | 40 | 0.24 (0.21 to 0.33) | 0.15 (0.14 to 0.19) | 0.11 (0.07 to 0.13) | 0.07 (0.06 to 0.08) |
| input_x_gradient | 45 | 0.20 (0.18 to 0.22) | 0.15 (0.14 to 0.16) | 0.14 (0.12 to 0.15) | 0.08 (0.07 to 0.09) |
| change in AUROC, region set to zero | 45 | -0.055 (-0.099 to +0.008) | +0.005 (-0.016 to +0.027) | -0.002 (-0.015 to +0.030) | -0.005 (-0.055 to +0.015) |

CNNs left out of a method (no result): lrp_z: none; lrp_a2b1: none; deep_taylor: split 0 run 3, split 1 run 2, split 6 run 0, split 8 run 0, split 8 run 2; input_x_gradient: none

Correlation between the maps of two methods for the same CNN, median over CNNs (lowest to highest):

- lrp_z and lrp_a2b1: -0.25 (-0.36 to 0.37), 45 CNNs
- lrp_z and deep_taylor: 0.13 (0.05 to 0.19), 40 CNNs
- lrp_z and input_x_gradient: 1.00 (1.00 to 1.00), 45 CNNs
- lrp_a2b1 and deep_taylor: -0.32 (-0.78 to 0.85), 40 CNNs
- lrp_a2b1 and input_x_gradient: -0.25 (-0.36 to 0.37), 45 CNNs
- deep_taylor and input_x_gradient: 0.13 (0.05 to 0.19), 40 CNNs

## Correctly predicted non-slowdowns: absolute relevance of each sample, weighted by the area of each grid cell, relative to the whole ocean

| | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|
| lrp_z | 1.38 (1.32 to 1.46) | 1.41 (1.36 to 1.43) | 1.35 (1.22 to 1.39) | 1.45 (1.36 to 1.54) |
| lrp_a2b1 | 2.02 (1.43 to 2.61) | 1.13 (0.89 to 1.32) | 0.96 (0.75 to 1.13) | 1.25 (0.90 to 1.38) |
| deep_taylor | 2.23 (1.89 to 2.46) | 1.43 (1.39 to 1.74) | 1.06 (1.03 to 1.39) | 1.37 (1.30 to 1.39) |
| input_x_gradient | 1.38 (1.32 to 1.46) | 1.41 (1.36 to 1.43) | 1.35 (1.22 to 1.39) | 1.45 (1.36 to 1.54) |

## Correctly predicted non-slowdowns: same, per ocean grid cell

| | arctic | north_pacific | tropical_pacific | north_atlantic |
|---|---|---|---|---|
| lrp_z | 0.98 (0.94 to 1.03) | 1.53 (1.45 to 1.57) | 1.44 (1.27 to 1.49) | 1.62 (1.54 to 1.75) |
| lrp_a2b1 | 1.23 (0.85 to 2.79) | 1.01 (0.61 to 1.26) | 0.82 (0.51 to 1.06) | 1.20 (0.68 to 1.41) |
| deep_taylor | 1.41 (1.18 to 1.52) | 1.45 (1.37 to 1.74) | 1.02 (0.97 to 1.39) | 1.42 (1.33 to 1.52) |
| input_x_gradient | 0.98 (0.94 to 1.03) | 1.53 (1.45 to 1.57) | 1.44 (1.27 to 1.49) | 1.62 (1.54 to 1.75) |
