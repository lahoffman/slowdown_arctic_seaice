# Attribution methods and occlusion, all CNNs of `off1`

45 map files, 45 CNNs in xai_summary.md.

Median over CNNs (lowest to highest). Share = share of absolute relevance inside the region.

| | CNNs used | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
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
