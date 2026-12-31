# Attribution methods vs occlusion — tag `off1`

Region share = fraction of total |relevance| (TP composite, ocean cells) inside the region; area share = fraction a uniform map would give; ΔAUROC = occlusion result for the same network.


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
