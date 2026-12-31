# Attribution methods vs occlusion — tag `off1`

Region share = fraction of total |relevance| (TP composite, ocean cells) inside the region; area share = fraction a uniform map would give; ΔAUROC = occlusion result for the same network.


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
