# Attribution methods vs occlusion — tag `off1`

Region share = fraction of total |relevance| (TP composite, ocean cells) inside the region; area share = fraction a uniform map would give; ΔAUROC = occlusion result for the same network.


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
