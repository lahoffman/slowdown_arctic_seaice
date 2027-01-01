# Main Fig 4: LRP-z relevance and occlusion by region, 45 CNNs (JJA SST map, trend from year t+1)

Relevance = area-weighted mean absolute relevance in the region, absolute value taken for each slowdown, each CNN's map scaled to its 99th percentile.

| region | relevance, median over CNNs | lowest to highest | change in AUROC, median over CNNs | lowest to highest | p (t test over the nine splits) |
|---|---|---|---|---|---|
| arctic | 0.412 | 0.377 to 0.433 | -0.0554 | -0.0994 to +0.0082 | 0.003 |
| north_pacific | 0.415 | 0.354 to 0.454 | +0.0052 | -0.0158 to +0.0269 | 0.152 |
| tropical_pacific | 0.374 | 0.325 to 0.409 | -0.0015 | -0.0153 to +0.0298 | 0.763 |
| north_atlantic | 0.371 | 0.341 to 0.402 | -0.0052 | -0.0550 to +0.0148 | 0.128 |
| nino12 | 0.597 | 0.461 to 0.710 | +0.0007 | -0.0041 to +0.0040 | 0.086 |
| nino3 | 0.578 | 0.453 to 0.663 | -0.0010 | -0.0145 to +0.0173 | 0.844 |
| nino34 | 0.554 | 0.441 to 0.644 | -0.0001 | -0.0068 to +0.0200 | 0.552 |
| nino4 | 0.539 | 0.447 to 0.595 | +0.0005 | -0.0062 to +0.0054 | 0.555 |
| not_arctic | 0.275 | 0.251 to 0.295 | +0.0126 | -0.0543 to +0.1109 | 0.145 |
