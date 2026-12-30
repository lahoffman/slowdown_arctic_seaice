# Checks, sea ice extent, cmip7

September mean is over 1979 to 2014, in million km². Observed is about 6.

| model | members | expected | years | September mean | range across members | sectors / whole Arctic | cell area | check |
|---|---|---|---|---|---|---|---|---|
| IPSL-CM7A | 1 | not set | 1850 to 2021 | 5.18 | 5.18 to 5.18 | not run | areacello file | ok |
| MRI-ESM3-4 | 4 | not set | 1850 to 2021 | 7.63 | 7.52 to 7.71 | not run | areacello file | ok |
| UKCM2-0-LL | 21 | not set | 1850 to 2021 | 7.39 | 6.84 to 8.03 | not run | areacello file | ok |
| UKESM1-3-LL | 6 | not set | 1850 to 2022 | 6.24 | 5.89 to 6.78 | not run | areacello file | 70 missing months |

Failed:
- CAS-ESM2-1-CSM: ValueError: no cell area file, and the grid is not a regular latitude and longitude grid
- CanESM5-1: ValueError: no cell area file, and the grid is not a regular latitude and longitude grid
- CanESM6-0-MR: ValueError: no cell area file, and the grid is not a regular latitude and longitude grid
- FGOALS-g3-5: ValueError: no cell area file, and the grid is not a regular latitude and longitude grid
