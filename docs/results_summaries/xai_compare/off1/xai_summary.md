# Attribution methods vs occlusion — tag `off1`

Region share = fraction of total |relevance| (TP composite, ocean cells) inside the region; area share = fraction a uniform map would give; ΔAUROC = occlusion result for the same network.


## split 0 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.14 | 0.09 |
| lrp_a2b1 | 0.23 | 0.10 | 0.10 | 0.06 |
| deep_taylor | 0.33 | 0.18 | 0.07 | 0.07 |
| input_x_gradient | 0.20 | 0.14 | 0.14 | 0.09 |
| **occlusion ΔAUROC** | -0.042 | -0.007 | -0.002 | +0.001 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.34 | 0.05 | 1.00 |
| lrp_a2b1 | -0.34 | 1.00 | -0.37 | -0.34 |
| deep_taylor | 0.05 | -0.37 | 1.00 | 0.05 |
| input_x_gradient | 1.00 | -0.34 | 0.05 | 1.00 |

## split 0 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.15 | 0.08 |
| lrp_a2b1 | 0.16 | 0.10 | 0.09 | 0.06 |
| deep_taylor | 0.24 | 0.15 | 0.12 | 0.08 |
| input_x_gradient | 0.20 | 0.14 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.011 | -0.016 | -0.003 | +0.008 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.01 | 0.08 | 1.00 |
| lrp_a2b1 | 0.01 | 1.00 | -0.31 | 0.01 |
| deep_taylor | 0.08 | -0.31 | 1.00 | 0.08 |
| input_x_gradient | 1.00 | 0.01 | 0.08 | 1.00 |

## split 0 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.14 | 0.13 | 0.08 |
| lrp_a2b1 | 0.28 | 0.10 | 0.07 | 0.05 |
| deep_taylor | 0.32 | 0.19 | 0.07 | 0.07 |
| input_x_gradient | 0.19 | 0.14 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.038 | +0.005 | +0.001 | +0.003 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.25 | 0.07 | 1.00 |
| lrp_a2b1 | -0.25 | 1.00 | -0.30 | -0.25 |
| deep_taylor | 0.07 | -0.30 | 1.00 | 0.07 |
| input_x_gradient | 1.00 | -0.25 | 0.07 | 1.00 |

## split 0 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.13 | 0.09 |
| lrp_a2b1 | 0.25 | 0.06 | 0.06 | 0.04 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 0.20 | 0.14 | 0.13 | 0.09 |
| **occlusion ΔAUROC** | -0.031 | +0.010 | -0.003 | -0.000 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.30 | nan | 1.00 |
| lrp_a2b1 | -0.30 | 1.00 | nan | -0.30 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 1.00 | -0.30 | nan | 1.00 |

## split 0 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.14 | 0.14 | 0.09 |
| lrp_a2b1 | 0.19 | 0.07 | 0.07 | 0.05 |
| deep_taylor | 0.25 | 0.15 | 0.11 | 0.07 |
| input_x_gradient | 0.21 | 0.14 | 0.14 | 0.09 |
| **occlusion ΔAUROC** | -0.031 | -0.006 | -0.001 | +0.005 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.29 | 0.13 | 1.00 |
| lrp_a2b1 | -0.29 | 1.00 | -0.67 | -0.29 |
| deep_taylor | 0.13 | -0.67 | 1.00 | 0.13 |
| input_x_gradient | 1.00 | -0.29 | 0.13 | 1.00 |

## split 1 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.13 | 0.08 |
| lrp_a2b1 | 0.37 | 0.08 | 0.08 | 0.05 |
| deep_taylor | 0.22 | 0.16 | 0.11 | 0.07 |
| input_x_gradient | 0.20 | 0.14 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.079 | +0.004 | -0.004 | -0.005 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.32 | 0.15 | 1.00 |
| lrp_a2b1 | -0.32 | 1.00 | -0.37 | -0.32 |
| deep_taylor | 0.15 | -0.37 | 1.00 | 0.15 |
| input_x_gradient | 1.00 | -0.32 | 0.15 | 1.00 |

## split 1 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.19 | 0.10 | 0.09 | 0.07 |
| deep_taylor | 0.23 | 0.14 | 0.12 | 0.08 |
| input_x_gradient | 0.20 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.066 | +0.015 | -0.004 | -0.004 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.22 | 0.06 | 1.00 |
| lrp_a2b1 | -0.22 | 1.00 | -0.69 | -0.22 |
| deep_taylor | 0.06 | -0.69 | 1.00 | 0.06 |
| input_x_gradient | 1.00 | -0.22 | 0.06 | 1.00 |

## split 1 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.12 | 0.08 |
| lrp_a2b1 | 0.55 | 0.05 | 0.05 | 0.03 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 0.20 | 0.14 | 0.12 | 0.08 |
| **occlusion ΔAUROC** | -0.073 | +0.006 | -0.004 | -0.007 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.31 | nan | 1.00 |
| lrp_a2b1 | -0.31 | 1.00 | nan | -0.31 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 1.00 | -0.31 | nan | 1.00 |

## split 1 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.14 | 0.15 | 0.08 |
| lrp_a2b1 | 0.24 | 0.12 | 0.10 | 0.05 |
| deep_taylor | 0.23 | 0.14 | 0.13 | 0.07 |
| input_x_gradient | 0.21 | 0.14 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.076 | +0.024 | -0.004 | -0.003 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.33 | 0.14 | 1.00 |
| lrp_a2b1 | 0.33 | 1.00 | 0.81 | 0.33 |
| deep_taylor | 0.14 | 0.81 | 1.00 | 0.14 |
| input_x_gradient | 1.00 | 0.33 | 0.14 | 1.00 |

## split 1 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.15 | 0.08 |
| lrp_a2b1 | 0.19 | 0.07 | 0.07 | 0.05 |
| deep_taylor | 0.24 | 0.14 | 0.13 | 0.07 |
| input_x_gradient | 0.20 | 0.14 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.067 | +0.015 | +0.001 | -0.013 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.02 | 0.11 | 1.00 |
| lrp_a2b1 | 0.02 | 1.00 | -0.08 | 0.02 |
| deep_taylor | 0.11 | -0.08 | 1.00 | 0.11 |
| input_x_gradient | 1.00 | 0.02 | 0.11 | 1.00 |

## split 2 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.26 | 0.12 | 0.09 | 0.07 |
| deep_taylor | 0.23 | 0.14 | 0.11 | 0.08 |
| input_x_gradient | 0.21 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.001 | -0.015 | -0.003 | -0.000 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.32 | 0.12 | 1.00 |
| lrp_a2b1 | 0.32 | 1.00 | 0.79 | 0.32 |
| deep_taylor | 0.12 | 0.79 | 1.00 | 0.12 |
| input_x_gradient | 1.00 | 0.32 | 0.12 | 1.00 |

## split 2 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.14 | 0.08 |
| lrp_a2b1 | 0.23 | 0.08 | 0.08 | 0.06 |
| deep_taylor | 0.24 | 0.14 | 0.12 | 0.07 |
| input_x_gradient | 0.20 | 0.14 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.000 | -0.008 | -0.004 | -0.012 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.14 | 0.14 | 1.00 |
| lrp_a2b1 | 0.14 | 1.00 | 0.13 | 0.14 |
| deep_taylor | 0.14 | 0.13 | 1.00 | 0.14 |
| input_x_gradient | 1.00 | 0.14 | 0.14 | 1.00 |

## split 2 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.14 | 0.13 | 0.09 |
| lrp_a2b1 | 0.32 | 0.09 | 0.08 | 0.05 |
| deep_taylor | 0.26 | 0.15 | 0.11 | 0.06 |
| input_x_gradient | 0.19 | 0.14 | 0.13 | 0.09 |
| **occlusion ΔAUROC** | -0.017 | -0.002 | -0.015 | -0.016 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.35 | 0.19 | 1.00 |
| lrp_a2b1 | -0.35 | 1.00 | -0.59 | -0.35 |
| deep_taylor | 0.19 | -0.59 | 1.00 | 0.19 |
| input_x_gradient | 1.00 | -0.35 | 0.19 | 1.00 |

## split 2 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.15 | 0.15 | 0.08 |
| lrp_a2b1 | 0.25 | 0.12 | 0.09 | 0.05 |
| deep_taylor | 0.23 | 0.14 | 0.12 | 0.07 |
| input_x_gradient | 0.21 | 0.15 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | +0.007 | -0.011 | +0.007 | -0.002 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.32 | 0.12 | 1.00 |
| lrp_a2b1 | 0.32 | 1.00 | 0.79 | 0.32 |
| deep_taylor | 0.12 | 0.79 | 1.00 | 0.12 |
| input_x_gradient | 1.00 | 0.32 | 0.12 | 1.00 |

## split 2 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.15 | 0.12 | 0.08 |
| lrp_a2b1 | 0.32 | 0.08 | 0.07 | 0.05 |
| deep_taylor | 0.26 | 0.15 | 0.11 | 0.06 |
| input_x_gradient | 0.21 | 0.15 | 0.12 | 0.08 |
| **occlusion ΔAUROC** | -0.007 | -0.008 | -0.002 | -0.014 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.25 | 0.16 | 1.00 |
| lrp_a2b1 | -0.25 | 1.00 | -0.60 | -0.25 |
| deep_taylor | 0.16 | -0.60 | 1.00 | 0.16 |
| input_x_gradient | 1.00 | -0.25 | 0.16 | 1.00 |

## split 3 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.16 | 0.13 | 0.09 |
| lrp_a2b1 | 0.21 | 0.10 | 0.08 | 0.05 |
| deep_taylor | 0.24 | 0.17 | 0.11 | 0.07 |
| input_x_gradient | 0.20 | 0.16 | 0.13 | 0.09 |
| **occlusion ΔAUROC** | -0.067 | +0.019 | -0.001 | +0.011 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.28 | 0.15 | 1.00 |
| lrp_a2b1 | -0.28 | 1.00 | -0.51 | -0.28 |
| deep_taylor | 0.15 | -0.51 | 1.00 | 0.15 |
| input_x_gradient | 1.00 | -0.28 | 0.15 | 1.00 |

## split 3 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.18 | 0.16 | 0.14 | 0.09 |
| lrp_a2b1 | 0.30 | 0.07 | 0.06 | 0.03 |
| deep_taylor | 0.25 | 0.17 | 0.10 | 0.06 |
| input_x_gradient | 0.18 | 0.16 | 0.14 | 0.09 |
| **occlusion ΔAUROC** | -0.060 | +0.010 | +0.014 | +0.008 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.29 | 0.16 | 1.00 |
| lrp_a2b1 | -0.29 | 1.00 | -0.35 | -0.29 |
| deep_taylor | 0.16 | -0.35 | 1.00 | 0.16 |
| input_x_gradient | 1.00 | -0.29 | 0.16 | 1.00 |

## split 3 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.24 | 0.15 | 0.09 | 0.06 |
| deep_taylor | 0.23 | 0.16 | 0.12 | 0.07 |
| input_x_gradient | 0.19 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.070 | +0.000 | -0.010 | +0.010 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.35 | 0.13 | 1.00 |
| lrp_a2b1 | 0.35 | 1.00 | 0.76 | 0.35 |
| deep_taylor | 0.13 | 0.76 | 1.00 | 0.13 |
| input_x_gradient | 1.00 | 0.35 | 0.13 | 1.00 |

## split 3 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.23 | 0.13 | 0.09 | 0.06 |
| deep_taylor | 0.23 | 0.14 | 0.11 | 0.08 |
| input_x_gradient | 0.19 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.066 | -0.003 | -0.005 | +0.009 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.27 | 0.11 | 1.00 |
| lrp_a2b1 | 0.27 | 1.00 | 0.81 | 0.27 |
| deep_taylor | 0.11 | 0.81 | 1.00 | 0.11 |
| input_x_gradient | 1.00 | 0.27 | 0.11 | 1.00 |

## split 3 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.26 | 0.10 | 0.05 | 0.05 |
| deep_taylor | 0.24 | 0.15 | 0.12 | 0.07 |
| input_x_gradient | 0.20 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.066 | +0.003 | -0.011 | +0.011 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.03 | 0.12 | 1.00 |
| lrp_a2b1 | 0.03 | 1.00 | -0.12 | 0.03 |
| deep_taylor | 0.12 | -0.12 | 1.00 | 0.12 |
| input_x_gradient | 1.00 | 0.03 | 0.12 | 1.00 |

## split 4 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.16 | 0.14 | 0.08 |
| lrp_a2b1 | 0.23 | 0.14 | 0.11 | 0.06 |
| deep_taylor | 0.22 | 0.16 | 0.12 | 0.07 |
| input_x_gradient | 0.20 | 0.16 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | +0.001 | -0.005 | -0.002 | +0.012 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.32 | 0.12 | 1.00 |
| lrp_a2b1 | 0.32 | 1.00 | 0.84 | 0.32 |
| deep_taylor | 0.12 | 0.84 | 1.00 | 0.12 |
| input_x_gradient | 1.00 | 0.32 | 0.12 | 1.00 |

## split 4 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.16 | 0.14 | 0.08 |
| lrp_a2b1 | 0.25 | 0.14 | 0.09 | 0.06 |
| deep_taylor | 0.23 | 0.15 | 0.11 | 0.08 |
| input_x_gradient | 0.20 | 0.16 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.015 | +0.000 | +0.001 | -0.001 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.32 | 0.11 | 1.00 |
| lrp_a2b1 | 0.32 | 1.00 | 0.83 | 0.32 |
| deep_taylor | 0.11 | 0.83 | 1.00 | 0.11 |
| input_x_gradient | 1.00 | 0.32 | 0.11 | 1.00 |

## split 4 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.16 | 0.13 | 0.08 |
| lrp_a2b1 | 0.31 | 0.08 | 0.05 | 0.04 |
| deep_taylor | 0.24 | 0.17 | 0.11 | 0.07 |
| input_x_gradient | 0.19 | 0.16 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | +0.001 | +0.007 | +0.009 | +0.010 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.24 | 0.19 | 1.00 |
| lrp_a2b1 | -0.24 | 1.00 | -0.48 | -0.24 |
| deep_taylor | 0.19 | -0.48 | 1.00 | 0.19 |
| input_x_gradient | 1.00 | -0.24 | 0.19 | 1.00 |

## split 4 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.18 | 0.09 | 0.09 | 0.06 |
| deep_taylor | 0.24 | 0.16 | 0.12 | 0.06 |
| input_x_gradient | 0.19 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | +0.008 | +0.004 | +0.003 | +0.000 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.25 | 0.19 | 1.00 |
| lrp_a2b1 | -0.25 | 1.00 | -0.41 | -0.25 |
| deep_taylor | 0.19 | -0.41 | 1.00 | 0.19 |
| input_x_gradient | 1.00 | -0.25 | 0.19 | 1.00 |

## split 4 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.19 | 0.12 | 0.10 | 0.07 |
| deep_taylor | 0.24 | 0.16 | 0.11 | 0.07 |
| input_x_gradient | 0.20 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.012 | +0.005 | +0.003 | +0.015 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.27 | 0.11 | 1.00 |
| lrp_a2b1 | -0.27 | 1.00 | -0.77 | -0.27 |
| deep_taylor | 0.11 | -0.77 | 1.00 | 0.11 |
| input_x_gradient | 1.00 | -0.27 | 0.11 | 1.00 |

## split 5 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.16 | 0.14 | 0.07 |
| lrp_a2b1 | 0.20 | 0.11 | 0.10 | 0.06 |
| deep_taylor | 0.24 | 0.15 | 0.11 | 0.07 |
| input_x_gradient | 0.21 | 0.16 | 0.14 | 0.07 |
| **occlusion ΔAUROC** | -0.063 | +0.021 | +0.008 | -0.046 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.03 | 0.13 | 1.00 |
| lrp_a2b1 | -0.03 | 1.00 | -0.26 | -0.03 |
| deep_taylor | 0.13 | -0.26 | 1.00 | 0.13 |
| input_x_gradient | 1.00 | -0.03 | 0.13 | 1.00 |

## split 5 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.15 | 0.13 | 0.08 |
| lrp_a2b1 | 0.18 | 0.12 | 0.12 | 0.07 |
| deep_taylor | 0.23 | 0.16 | 0.11 | 0.07 |
| input_x_gradient | 0.20 | 0.15 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.058 | +0.027 | +0.017 | -0.042 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.29 | 0.14 | 1.00 |
| lrp_a2b1 | -0.29 | 1.00 | -0.78 | -0.29 |
| deep_taylor | 0.14 | -0.78 | 1.00 | 0.14 |
| input_x_gradient | 1.00 | -0.29 | 0.14 | 1.00 |

## split 5 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.14 | 0.13 | 0.08 |
| lrp_a2b1 | 0.31 | 0.08 | 0.07 | 0.04 |
| deep_taylor | 0.24 | 0.15 | 0.12 | 0.06 |
| input_x_gradient | 0.19 | 0.14 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.065 | +0.026 | +0.009 | -0.047 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.34 | 0.18 | 1.00 |
| lrp_a2b1 | -0.34 | 1.00 | -0.61 | -0.34 |
| deep_taylor | 0.18 | -0.61 | 1.00 | 0.18 |
| input_x_gradient | 1.00 | -0.34 | 0.18 | 1.00 |

## split 5 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.16 | 0.14 | 0.08 |
| lrp_a2b1 | 0.22 | 0.15 | 0.09 | 0.06 |
| deep_taylor | 0.21 | 0.16 | 0.11 | 0.08 |
| input_x_gradient | 0.20 | 0.16 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.059 | +0.022 | +0.030 | -0.038 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.36 | 0.12 | 1.00 |
| lrp_a2b1 | 0.36 | 1.00 | 0.81 | 0.36 |
| deep_taylor | 0.12 | 0.81 | 1.00 | 0.12 |
| input_x_gradient | 1.00 | 0.36 | 0.12 | 1.00 |

## split 5 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.15 | 0.13 | 0.08 |
| lrp_a2b1 | 0.29 | 0.12 | 0.06 | 0.04 |
| deep_taylor | 0.25 | 0.16 | 0.11 | 0.07 |
| input_x_gradient | 0.21 | 0.15 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.072 | +0.024 | +0.024 | -0.041 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.32 | 0.15 | 1.00 |
| lrp_a2b1 | 0.32 | 1.00 | 0.68 | 0.32 |
| deep_taylor | 0.15 | 0.68 | 1.00 | 0.15 |
| input_x_gradient | 1.00 | 0.32 | 0.15 | 1.00 |

## split 6 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.18 | 0.14 | 0.13 | 0.08 |
| lrp_a2b1 | 0.20 | 0.08 | 0.06 | 0.04 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 0.18 | 0.14 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.024 | -0.000 | +0.009 | -0.021 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.35 | nan | 1.00 |
| lrp_a2b1 | -0.35 | 1.00 | nan | -0.35 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 1.00 | -0.35 | nan | 1.00 |

## split 6 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.18 | 0.15 | 0.15 | 0.08 |
| lrp_a2b1 | 0.24 | 0.16 | 0.08 | 0.06 |
| deep_taylor | 0.22 | 0.16 | 0.12 | 0.08 |
| input_x_gradient | 0.18 | 0.15 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.025 | +0.003 | +0.004 | -0.014 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.35 | 0.17 | 1.00 |
| lrp_a2b1 | 0.35 | 1.00 | 0.76 | 0.35 |
| deep_taylor | 0.17 | 0.76 | 1.00 | 0.17 |
| input_x_gradient | 1.00 | 0.35 | 0.17 | 1.00 |

## split 6 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.15 | 0.12 | 0.07 |
| lrp_a2b1 | 0.26 | 0.12 | 0.08 | 0.06 |
| deep_taylor | 0.26 | 0.14 | 0.10 | 0.08 |
| input_x_gradient | 0.19 | 0.15 | 0.12 | 0.07 |
| **occlusion ΔAUROC** | -0.022 | +0.006 | +0.009 | -0.023 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.34 | 0.16 | 1.00 |
| lrp_a2b1 | -0.34 | 1.00 | -0.56 | -0.34 |
| deep_taylor | 0.16 | -0.56 | 1.00 | 0.16 |
| input_x_gradient | 1.00 | -0.34 | 0.16 | 1.00 |

## split 6 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.14 | 0.13 | 0.08 |
| lrp_a2b1 | 0.22 | 0.11 | 0.10 | 0.06 |
| deep_taylor | 0.28 | 0.14 | 0.10 | 0.07 |
| input_x_gradient | 0.20 | 0.14 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.024 | +0.006 | +0.006 | -0.023 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.32 | 0.12 | 1.00 |
| lrp_a2b1 | -0.32 | 1.00 | -0.66 | -0.32 |
| deep_taylor | 0.12 | -0.66 | 1.00 | 0.12 |
| input_x_gradient | 1.00 | -0.32 | 0.12 | 1.00 |

## split 6 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.25 | 0.11 | 0.09 | 0.06 |
| deep_taylor | 0.26 | 0.15 | 0.11 | 0.07 |
| input_x_gradient | 0.21 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.018 | +0.001 | +0.003 | -0.025 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.34 | 0.16 | 1.00 |
| lrp_a2b1 | -0.34 | 1.00 | -0.60 | -0.34 |
| deep_taylor | 0.16 | -0.60 | 1.00 | 0.16 |
| input_x_gradient | 1.00 | -0.34 | 0.16 | 1.00 |

## split 7 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.18 | 0.15 | 0.15 | 0.08 |
| lrp_a2b1 | 0.21 | 0.08 | 0.07 | 0.04 |
| deep_taylor | 0.26 | 0.16 | 0.12 | 0.08 |
| input_x_gradient | 0.18 | 0.15 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.094 | +0.010 | +0.001 | -0.055 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.29 | 0.09 | 1.00 |
| lrp_a2b1 | -0.29 | 1.00 | -0.33 | -0.29 |
| deep_taylor | 0.09 | -0.33 | 1.00 | 0.09 |
| input_x_gradient | 1.00 | -0.29 | 0.09 | 1.00 |

## split 7 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.21 | 0.14 | 0.14 | 0.08 |
| lrp_a2b1 | 0.18 | 0.09 | 0.10 | 0.06 |
| deep_taylor | 0.24 | 0.16 | 0.13 | 0.07 |
| input_x_gradient | 0.21 | 0.14 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.099 | +0.006 | -0.014 | -0.039 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.28 | 0.13 | 1.00 |
| lrp_a2b1 | -0.28 | 1.00 | -0.60 | -0.28 |
| deep_taylor | 0.13 | -0.60 | 1.00 | 0.13 |
| input_x_gradient | 1.00 | -0.28 | 0.13 | 1.00 |

## split 7 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.15 | 0.15 | 0.08 |
| lrp_a2b1 | 0.26 | 0.14 | 0.09 | 0.07 |
| deep_taylor | 0.24 | 0.15 | 0.11 | 0.08 |
| input_x_gradient | 0.20 | 0.15 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.069 | +0.004 | -0.014 | -0.029 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.27 | 0.08 | 1.00 |
| lrp_a2b1 | 0.27 | 1.00 | 0.83 | 0.27 |
| deep_taylor | 0.08 | 0.83 | 1.00 | 0.08 |
| input_x_gradient | 1.00 | 0.27 | 0.08 | 1.00 |

## split 7 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.15 | 0.15 | 0.08 |
| lrp_a2b1 | 0.21 | 0.11 | 0.09 | 0.05 |
| deep_taylor | 0.24 | 0.15 | 0.13 | 0.07 |
| input_x_gradient | 0.19 | 0.15 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.099 | +0.005 | -0.011 | -0.022 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.33 | 0.13 | 1.00 |
| lrp_a2b1 | 0.33 | 1.00 | 0.82 | 0.33 |
| deep_taylor | 0.13 | 0.82 | 1.00 | 0.13 |
| input_x_gradient | 1.00 | 0.33 | 0.13 | 1.00 |

## split 7 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.14 | 0.15 | 0.08 |
| lrp_a2b1 | 0.20 | 0.12 | 0.10 | 0.06 |
| deep_taylor | 0.23 | 0.18 | 0.13 | 0.07 |
| input_x_gradient | 0.19 | 0.14 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.091 | +0.000 | -0.009 | -0.031 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.28 | 0.11 | 1.00 |
| lrp_a2b1 | -0.28 | 1.00 | -0.71 | -0.28 |
| deep_taylor | 0.11 | -0.71 | 1.00 | 0.11 |
| input_x_gradient | 1.00 | -0.28 | 0.11 | 1.00 |

## split 8 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.18 | 0.16 | 0.13 | 0.08 |
| lrp_a2b1 | 0.26 | 0.09 | 0.08 | 0.05 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 0.18 | 0.16 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.050 | +0.011 | -0.001 | -0.009 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.36 | nan | 1.00 |
| lrp_a2b1 | -0.36 | 1.00 | nan | -0.36 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 1.00 | -0.36 | nan | 1.00 |

## split 8 run 1

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.15 | 0.14 | 0.08 |
| lrp_a2b1 | 0.18 | 0.10 | 0.09 | 0.06 |
| deep_taylor | 0.23 | 0.15 | 0.11 | 0.07 |
| input_x_gradient | 0.20 | 0.15 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.056 | +0.018 | -0.011 | -0.002 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.25 | 0.10 | 1.00 |
| lrp_a2b1 | -0.25 | 1.00 | -0.66 | -0.25 |
| deep_taylor | 0.10 | -0.66 | 1.00 | 0.10 |
| input_x_gradient | 1.00 | -0.25 | 0.10 | 1.00 |

## split 8 run 2

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.19 | 0.16 | 0.13 | 0.08 |
| lrp_a2b1 | 0.37 | 0.08 | 0.06 | 0.05 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 0.19 | 0.16 | 0.13 | 0.08 |
| **occlusion ΔAUROC** | -0.055 | +0.006 | -0.005 | -0.011 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | -0.33 | nan | 1.00 |
| lrp_a2b1 | -0.33 | 1.00 | nan | -0.33 |
| deep_taylor | nan | nan | nan | nan |
| input_x_gradient | 1.00 | -0.33 | nan | 1.00 |

## split 8 run 3

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.20 | 0.15 | 0.15 | 0.08 |
| lrp_a2b1 | 0.24 | 0.14 | 0.10 | 0.06 |
| deep_taylor | 0.22 | 0.15 | 0.13 | 0.07 |
| input_x_gradient | 0.20 | 0.15 | 0.15 | 0.08 |
| **occlusion ΔAUROC** | -0.055 | +0.008 | -0.012 | +0.003 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.37 | 0.15 | 1.00 |
| lrp_a2b1 | 0.37 | 1.00 | 0.85 | 0.37 |
| deep_taylor | 0.15 | 0.85 | 1.00 | 0.15 |
| input_x_gradient | 1.00 | 0.37 | 0.15 | 1.00 |

## split 8 run 4

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.22 | 0.14 | 0.14 | 0.08 |
| lrp_a2b1 | 0.21 | 0.12 | 0.09 | 0.05 |
| deep_taylor | 0.23 | 0.15 | 0.12 | 0.08 |
| input_x_gradient | 0.22 | 0.14 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | -0.058 | +0.008 | -0.009 | -0.003 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.32 | 0.10 | 1.00 |
| lrp_a2b1 | 0.32 | 1.00 | 0.84 | 0.32 |
| deep_taylor | 0.10 | 0.84 | 1.00 | 0.10 |
| input_x_gradient | 1.00 | 0.32 | 0.10 | 1.00 |
