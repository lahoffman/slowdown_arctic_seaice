# Attribution methods vs occlusion — tag `cnn_sstmap-sie_slowdown_dt0`

Region share = fraction of total |relevance| (TP composite, ocean cells) inside the region; area share = fraction a uniform map would give; ΔAUROC = occlusion result for the same network.


## split 2 run 0

| method | arctic (area 0.04) | north_pacific (area 0.11) | tropical_pacific (area 0.16) | north_atlantic (area 0.05) |
|---|---|---|---|---|
| lrp_z | 0.25 | 0.12 | 0.14 | 0.08 |
| lrp_a2b1 | 0.39 | 0.07 | 0.09 | 0.07 |
| deep_taylor | 0.25 | 0.11 | 0.14 | 0.10 |
| input_x_gradient | 0.25 | 0.12 | 0.14 | 0.08 |
| **occlusion ΔAUROC** | +0.018 | +0.004 | -0.002 | -0.003 |

Inter-method spatial correlation of TP composites (ocean cells):

| | lrp_z | lrp_a2b1 | deep_taylor | input_x_gradient |
|---|---|---|---|---|
| lrp_z | 1.00 | 0.61 | 0.55 | 1.00 |
| lrp_a2b1 | 0.61 | 1.00 | 0.54 | 0.61 |
| deep_taylor | 0.55 | 0.54 | 1.00 | 0.55 |
| input_x_gradient | 1.00 | 0.61 | 0.55 | 1.00 |
