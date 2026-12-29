# CMIP6 and CMIP7 plan: sea ice extent, forced response, regression

Dec 28, 2026 · @Lauren Hoffman

## Purpose and scope

The CMIP data answers one question for the paper. Does the link between sea ice extent in the starting year and the ten-year trend that follows appear in other climate models the way it does in the CESM2 Large Ensemble?

- **Regression only.** Linear regression and logistic regression. No neural networks. Most of these models have too few members to train one, and the networks need sea surface temperature maps, which are not part of this download.
- **Input is sea ice extent only.** Sea surface temperature was not downloaded. Adding it is a separate decision, listed at the end.
- **Same recipe as CESM2.** September extent, forced response removed, same definitions of trend and slowdown, same code.
- **Where it goes in the paper.** The cross-model check at the end of Results I in `manuscript_aies/main_v3.tex`.

This doc stands apart from the two-day plan. Nothing here is required for the paper to go out.

## What is in the bucket

Monthly sea ice concentration from the historical experiment, plus ocean cell area for each model. The download started on 28 December and was still running when this was written, so confirm the list against `cmip_download.log`.

| Archive | Climate models | Members | Years |
| --- | --- | --- | --- |
| CMIP6 | ACCESS-CM2 (10), ACCESS-ESM1-5 (40), CanESM5 (25), IPSL-CM6A-LR (33), MIROC6 (50), MRI-ESM2-0 (10) | 168 in total, the first by number for each model, matching the counts in Hoffman et al. (2025) Table S1 | 1850 to 2014 |
| CMIP7 | CAS-ESM2-1-CSM, CanESM5-1, CanESM6-0-MR, FGOALS-g3-5, ICON-XPP-1-1, IPSL-CM7A, MRI-ESM3-4, UKCM2-0-LL, UKESM1-3-LL | Every member published. Counts not yet known. | 1850 to about 2021 |

Where it sits.

- `s3://arcticwatch/cmip6/mon/siconc/<climate model>/` and `s3://arcticwatch/cmip7/mon/siconc/<climate model>/`
- `s3://arcticwatch/cmip6/fx/areacello/<climate model>/` and the same under `cmip7`
- Endpoint `https://s3-west.nrp-nautilus.io`. Download script `scripts/00_cmip_siconc_to_s3.py`.

What is not there.

- **Sea surface temperature.** No Niño 3.4, IPO, AMO or Arctic sea surface temperature index can be built from this download.
- **Years after 2014 for CMIP6.** Those sit in the scenario experiments, which were not downloaded.

## Step 1. Sea ice extent

One new script reads each model from the bucket and writes one small file per model. Suggested name `scripts/11_cmip_sea_ice_extent.py`.

1. Open sea ice concentration and cell area for one model.
2. Check the units. Some models store percent (0 to 100) and some store a fraction (0 to 1).
3. Check that the cell area grid has the same shape as the concentration grid. If it does not, that model’s sea ice is stored on the atmosphere grid and needs the atmosphere cell area instead.
4. Extent is the summed area of cells north of the equator where concentration is at least 15 percent.
5. Keep all twelve months. September is the one the paper uses.
6. Repeat for each sector.

### Sectors

The seven sectors of Richaud et al. (2026), which follow Koenigk et al. (2016).

- Barents and Kara Seas
- Beaufort Sea
- Central Arctic
- Chukchi and Bering Seas
- Greenland Sea
- East Canadian Arctic
- Siberian Seas

Their code is written for one ocean grid, the one IPSL uses. For the other models, the sector boundaries are copied from [their code](https://forge.uclouvain.be/BenjaminRichaud/polarsectors) as latitude and longitude limits and applied to each model’s own grid. The boundaries still have to be read off their code. They are not written here because I have not verified them.

### Checks before moving on

- Mean September extent for 1979 to 2014 in each model is within a plausible range of the observed value, roughly 6 million square kilometres.
- The seven sectors add up to the whole-Arctic number, or the leftover is small and its location is known.
- Member count per model matches the table above.

### Output

One file per model with extent by member, year and month, and the same by sector. Save to `s3://arcticwatch/cmip6/derived/` and `s3://arcticwatch/cmip7/derived/`. The files are a few megabytes, so a copy can also sit in the repo data folder.

## Step 2. The forced response

The forced response is the average across members of the same climate model, taken year by year. Subtracting it from each member leaves that member’s internal variability. This is what the CESM2 Large Ensemble code already does, separately for its two forcing groups.

For CMIP, per climate model and per sector.

1. For each year, average September extent across that model’s members.
2. Subtract that average from each member.
3. Scale the result by the square root of N divided by N minus 1, where N is the number of members.

Step 3 matters for small ensembles. The average of 10 members still contains one tenth of each member’s own wiggles, so subtracting it removes a little real variability. The scaling puts it back. It changes the numbers by about 5 percent for 10 members and 1 percent for 50.

| Members in the model | What to do |
| --- | --- |
| 10 or more | Use the member average as above. All six CMIP6 models qualify. |
| Fewer than 10 | Leave out of the main figure. List them in a table. |

A model with one or two members has no reliable member average. The usual fallback is a smooth curve fitted through time for each member. That curve uses years after the starting year, which is the kind of leak the paper is about, so it stays out of the main result.

## Step 3. Same layout as the CESM2 Large Ensemble

The existing code takes September extent as a table of members by years, plus the list of years. Give it the same thing for each climate model and nothing downstream has to change.

- **One climate model at a time.** Models are never pooled. Each has its own mean state and its own variability.
- **Trends and labels.** Built with the existing `build_relative_dataset` in `src/data/cesm2le/slowdowns_relative.py`, using the same ten-year window and the same starting-year offsets of 0, 1 and 2 years.
- **Slowdown yes or no.** A trend more than one standard deviation above average, using that model’s own standard deviation.
- **Training and testing.** Split by member, as for CESM2, so no member appears on both sides.

### Years

CMIP6 ends in 2014. A ten-year window that starts one year after the starting year needs data through year plus 10, so the last usable starting year is 2004.

| Starting years | Samples per member | Smallest model (10 members) | Largest model (50 members) |
| --- | --- | --- | --- |
| 1990 to 2004, to match CESM2 | 15 | 150 | 750 |
| 1970 to 2004 | 35 | 350 | 1750 |

I recommend 1970 to 2004 for CMIP, with CESM2 rerun on the same years for a like-for-like comparison. Fifteen starting years per member is thin for a 10-member model.

## Step 4. Experiments

Two required runs per climate model and two optional ones. All are linear or logistic regression and each takes seconds.

### How to read a run name

`{model}_{inputs}_{outputs}_{delta-t}_{other}`, the same pattern as the experiment table in the two-day plan.

- **model.** `linear` or `logistic`.
- **inputs.** `sie` is the September sea ice extent anomaly in the starting year.
- **outputs.** `trend` is the ten-year trend anomaly. `slowdown` is yes or no.
- **delta-t.** `dt0` means the trend window starts in the starting year. `dt1` starts one year later. `dt2` starts two years later.
- **other.** The climate model, then the sector if there is one.

| # | Run name | Input | Output | Model | Trend window | What it gives |
| --- | --- | --- | --- | --- | --- | --- |
| C1 | `linear_sie_trend_dt0_<climate model>`, then `dt1`, `dt2` | Extent in the starting year | Ten-year trend | Linear regression | Starts 0, 1 and 2 years after the starting year | R² for each start, to set beside CESM2’s 0.276, 0.075 and 0.040 |
| C2 | `logistic_sie_slowdown_dt0_<climate model>`, then `dt1` | Extent in the starting year | Slowdown yes or no | Logistic regression | Starts 0 and 1 years after | AUROC, to set beside CESM2’s 0.77 and 0.61 |
| C3, optional | `linear_sie_trend_dt1_<climate model>_<sector>` | Sector extent in the starting year | Ten-year trend of that sector | Linear regression | Starts 1 year after | Which sectors carry the memory |
| C4, optional, needs a new download | `logistic_sie-indices_slowdown_dt1_<climate model>` | Extent and sea surface temperature indices | Slowdown yes or no | Logistic regression | Starts 1 year after | Whether the small IPO contribution holds in other models |

### The one figure

One point per climate model and per start of the trend window. The vertical axis is the R² measured in run C1. The horizontal axis is the R² that the closed-form expression predicts from that model’s year-to-year persistence of extent alone. Points on the diagonal mean the arithmetic explains the model. CESM2 and observations go on the same plot.

This needs one extra number per model, the correlation between extent in one year and the next, which comes from the same file.

## Decisions needed

| Question | My suggestion |
| --- | --- |
| Starting years for CMIP. 1990 to 2004 to match CESM2, or 1970 to 2004 for more samples? | 1970 to 2004, with CESM2 rerun on the same years. Please confirm that the CESM2 analysis starts in 1990. |
| Minimum number of members for a model to enter the main figure? | 10. |
| Download sea surface temperature so the index experiments (C4) can run? | Not for this paper. It is a second download of similar size and the indices would have to be rebuilt for each model. |
| Extend CMIP6 past 2014 with a scenario experiment, as in the 2025 paper? | Not for this paper. |
| Sectors. Use the seven from Richaud et al. (2026) and copy the boundaries from their code? | Yes. |
| CanESM5. The download took the first 25 members of the first physics version. Is that what the 2025 paper used? | Unknown. Check the old member list if it still exists. |

## Checklist

- [ ] Download finished. Every model shows `DONE` in `cmip_download.log` and none shows `FAILED` or `NOT FOUND`.
- [ ] Answer the decisions above.
- [ ] Write and run the sea ice extent script (Step 1). Whole Arctic first, sectors second.
- [ ] Run the three checks at the end of Step 1.
- [ ] Remove the forced response (Step 2).
- [ ] Run C1 and C2 for every model with 10 or more members.
- [ ] Rerun the same two on CESM2 for the same starting years.
- [ ] Make the one figure.
- [ ] Optional. Run C3 by sector.
