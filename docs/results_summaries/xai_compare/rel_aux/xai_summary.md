# Attribution methods vs occlusion — tag `rel_aux`

Region share = fraction of total |relevance| (TP composite, ocean cells) inside the region; area share = fraction a uniform map would give; ΔAUROC = occlusion result for the same network.


## split 2 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.22 | 0.13 | 0.14 | 0.09 |
| lrp_a2b1 | 0.30 | 0.08 | 0.08 | 0.06 |
| deep_taylor | 0.26 | 0.12 | 0.12 | 0.09 |
| input_x_gradient | 0.22 | 0.13 | 0.14 | 0.09 |
| **occlusion ΔAUROC** | -0.078 | -0.011 | +0.002 | -0.005 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.33 | 0.18 | 1.00 |
| lrp_a2b1 | 0.33 | 1.00 | 0.67 | 0.33 |
| deep_taylor | 0.18 | 0.67 | 1.00 | 0.18 |
| input_x_gradient | 1.00 | 0.33 | 0.18 | 1.00 |
