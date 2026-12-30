> Snapshot of the two-day plan as exported on 29 December 2026, kept for its 19-row experiment table.
> The live plan now has 12 experiments, renumbered on 30 December. Old to new: 11 is 1, 6 is 2, 1 is 3, 18 is 4,
> 10 and 15 are 5, 12 is 6, 7 to 9 unchanged, 13 is 10, 17 is 11. Left out: 2, 3, 4, 5, 14, 16.
>
> Results that came in after this export, by the old numbers:
> - 2, rerun with the SIE input working: AUROC 0.76 (logistic on SIE 0.77).
> - 9: AUROC 0.63.
> - 13, all nine splits: CNN R² 0.089, SIE alone 0.075, SIE with Niño 3.4 and IPO 0.083.
> - 18: run on the rerun of 2 on 29 December.
> - Indices rebuilt with the forcing-group mean removed: Arctic SST alone 0.62 on the window t+1 to t+10 (was 0.60).

# Two-day paper plan: experiments, figures, outline, checklist

Dec 28, 2026 · @Lauren Hoffman

This is the single plan for writing the paper in two days from work already done. It replaces `docs/PAPER_CHECKLIST.md` as the working list. The older plans stay in `docs/` for reference.

## Scope

The paper uses SST and sea ice extent only, in two parts.

- Part I. The onset coupling. A decadal trend that starts in the onset year contains the onset value, so any picture of the onset state appears to predict it.
- Part II. What gives predictive skill for September Arctic sea ice once the coupling is removed.

Out of this paper. Ocean heat content, thickness and volume, atmospheric fields, sector targets, the Labe and Barnes heat content test, and every new analysis from the December assessments. They go in future work.

### Predictability and predictive skill

They are different, and the paper should use each word for one thing only.

- Predictive skill is what a particular model achieves with particular inputs on held-out data. Everything we measured is predictive skill.
- Predictability is a property of the system. It is the ceiling on skill for any model given a stated set of information.
- Our numbers are a lower bound on the predictability of CESM2 from SST and extent. They are not the predictability of the real Arctic.

Safe wording is “predictive skill from SST and sea ice extent in CESM2-LE”. Avoid “sea ice is unpredictable” and “sources of predictability” as claims.

### Three things to confirm first

1. Venue. The October decision was Machine Learning: Earth. This plan uses the AIES template in `manuscript_aies/` as asked. The structure carries over either way.
2. “ASI index”. It does not appear in the repository. I have read it as the Arctic SST index, with the September extent anomaly as the sea ice index.
3. Run status. The table below reflects notes dated 16 September. Rows marked “confirm” were queued then.

### IPO numbers are provisional

Resolved on 29 December. Every regression experiment was rerun with the unfiltered IPO, and the numbers in the experiment table and the outline are the new ones. The IPO’s apparent skill was mostly the filter. Alone it fell from 0.66 to 0.56, and its added R² beyond extent fell from 0.027 to 0.003.

The IPO used in every experiment is the 13-year low-pass version (`ipo_filtered`, loaded in `src/analysis/baselines.py`). The filter runs forward and backward (`filtfilt`), so the value at onset year t contains several later years, which lie inside the target window. The IPO results in rows 6, 10, 12, 14, 15 and 17 need a rerun with `ipo_unfiltered`, which is already saved in the same file.

Smaller point. Niño 3.4 and the Arctic SST index use a centered 5-month running mean, so their JJA value includes September and October of the onset year. That does not reach into a window starting at t+1.

## Experiment table

Every run uses CESM2-LE with 100 members, JJA inputs, September extent, forced response removed by forcing group, and nine member-block splits. CNN rows are 45 networks each. Skill is test AUROC for yes or no targets and test R² for slopes.

Key to the columns.

- A, input. Map is the JJA SST map. Indices are Arctic SST, Niño 3.4, IPO and the AMO. The AMO is not yet computed, so rows 10 and 12 need one rerun with it. SIE is the September extent anomaly.
- B, output. Y/N is a slowdown above one standard deviation. Slope is the trend anomaly itself.
- C, model.
- D, timing. The input year is t. The window is the years the trend is fitted over.
- E, XAI.

Run name. `{model}_{inputs}_{outputs}_{delta-t}_{other}`, built from columns C, A, B and D.

- model. `cnn`, `logistic` or `linear`.
- inputs. `sstmap` is the JJA SST map. `sie` is the September extent anomaly. An index goes by its own name (`ipo`, `nino34`, `arcticsst`, `amo`), and `<inputs>` stands for whichever set is used. Two inputs are joined by a hyphen.
- outputs. `slowdown` is Y/N. `trend` is the slope. `rapidloss` is Y/N for the opposite tail.
- delta-t. Years between the input year and the first year of the trend window. `dt0` is window t to t+9. `dt1` is t+1 to t+10. `dt2` is t+2 to t+11.
- other. Only when needed. `w5` is a five-year window. Ten years is assumed when nothing is given.

The old tag column is what the code, the results folders on profx and the figure files are still called. Rows 3 and 7 test the same one-year gap built two ways. Row 3 moves the input back a year. Row 7 moves the window forward a year.

| # | Run name | Old tag or script | A input | B output | C model | D timing | E XAI | Result | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | `cnn_sstmap_slowdown_dt0` | `rel_base` | Map | Y/N, 10 yr | CNN | Window t to t+9 | LRP, occlusion | AUROC 0.72. All skill in the Arctic. | Done |
| 2 | `cnn_sstmap-sie_slowdown_dt0_sie-frozen` | `rel_aux` | Map and SIE | Y/N, 10 yr | CNN | Window t to t+9 | LRP, occlusion | Same as 1. The SIE input was frozen by a training bug. | Flawed. Rerun with the input working. |
| 3 | `cnn_sstmap_slowdown_dt1_input-year-before` | `rel_lag1` | Map from year t−1 | Y/N, 10 yr | CNN | Window t to t+9 | LRP, occlusion | AUROC 0.63, the same as row 7. F1 is below the always-yes rule. | Done |
| 4 | `cnn_sstmap_slowdown_dt0_open-water-only` | `rel_openwater` | Map with ice-covered cells set to zero | Y/N, 10 yr | CNN | Window t to t+9 | LRP, occlusion | AUROC 0.69. Row 1 with the full map has 0.72. Logistic on the Arctic SST index alone has 0.69, and on SIE alone 0.77. | Done |
| 5 | `cnn_sstmap_slowdown_dt0_decade-mean-input` | `rel_concurrent` | Decade-mean map | Y/N, 10 yr | CNN | Input t to t+9, window t to t+9 | Occlusion | Not interpretable. One split only. | Drop |
| 6 | `logistic_<inputs>_slowdown_dt0`, for example `logistic_sie_slowdown_dt0` | `07_baselines.py`, onset-inclusive | SIE, indices | Y/N, 10 yr | Logistic | Window t to t+9 | None | With the unfiltered IPO, 29 December. SIE 0.77. IPO 0.58, down from 0.66. SIE and IPO 0.78, down from 0.80. AMO 0.51. SIE and AMO 0.77. | Done |
| 7 | `cnn_sstmap_slowdown_dt1` | `off1` | Map | Y/N, 10 yr | CNN | Window t+1 to t+10 | LRP, occlusion | Finished. AUROC 0.62. | Confirm |
| 8 | `cnn_sstmap-sie_slowdown_dt1` | `off1_aux` | Map and SIE, warm start | Y/N, 10 yr | CNN | Window t+1 to t+10 | LRP, occlusion | AUROC 0.62 against 0.61 for SIE alone | Confirm full run |
| 9 | `cnn_sstmap-sie_slowdown_dt1_south-of-50N` | `off1_pacific` | Map south of 50°N and SIE | Y/N, 10 yr | CNN | Window t+1 to t+10 | Occlusion | Never trained in September. Training restarted 29 December. | Confirm |
| 10 | `logistic_<inputs>_slowdown_dt1`, for example `logistic_sie-ipo_slowdown_dt1` | `07_baselines.py --tag off1` | SIE, indices | Y/N, 10 yr | Logistic | Window t+1 to t+10 | None | With the unfiltered IPO, 29 December. SIE 0.61. Arctic SST 0.60. Niño 3.4 0.57. IPO 0.56, down from 0.66 with the filtered IPO. SIE and IPO 0.62, down from 0.68. AMO 0.53. SIE and AMO 0.61. Volume alone 0.65. | Done |
| 11 | `linear_sie_trend_dt0`, then `dt1`, `dt2`. Also `linear_globaltemp_globaltemp-trend_dt0`, then `dt1`, `dt2` | `09_gmt_coupling_check.py` | SIE at t, and global temperature at t for its own trend | Slope, 10 yr | Linear regression | Window starts at t, t+1, t+2 | None | SIE R² 0.276, 0.075, 0.040. Temperature 0.26, 0.03, 0.00. White noise 0.25, 0, 0. | Done |
| 12 | `linear_sie-then-<index>_trend_dt1_w10`, also `w3` and `w5`. Ends in `window-mean` when the index is averaged over the trend window | `09_residual_analysis.py` | SIE, then indices at onset or averaged over the window | Slope, 3, 5 and 10 yr | Linear regression, two stages | Window t+1 onward | None | With the unfiltered IPO, 29 December. SIE 0.075. IPO adds 0.003, down from 0.027. Niño 3.4 adds 0.005. Arctic SST adds 0.002. AMO adds 0.008. Window-mean indices add 0.010 at most. | Done |
| 13 | `cnn_sstmap-sie_trend_dt1` | `04_cesm2le_cnn_regress.py --tag off1_aux` | Map and SIE | Slope, 10 yr | CNN, regression head | Window t+1 to t+10 | None | R² 0.103. SIE alone 0.086. SIE with Niño 3.4 and IPO 0.103 (IPO provisional). CNN minus SIE alone +0.013, range −0.040 to +0.024. Three splits, two seeds. | Partial |
| 14 | `logistic_<inputs>_slowdown_dt0_w<years>_thr<threshold>` | `09_sensitivity_sweep.py` | SIE, indices | Y/N. Windows 8, 10, 12, 15 yr. Thresholds 0.5, 1, 1.5. | Logistic | Window starts at t | None | Ice state beats indices in every cell | Done on onset-inclusive only |
| 15 | `logistic_<inputs>_slowdown_dt1_w<years>` and `logistic_<inputs>_rapidloss_dt1_w<years>` | `09_rile_compare.py` | SIE, indices | Y/N for both tails. 3, 5, 10 yr. | Logistic | Window t+1 onward | None | Rerun 29 December. Slowdowns, SIE alone 0.64, 0.64, 0.61 at 3, 5, 10 yr. Rapid loss, SIE alone 0.57, 0.62, 0.65. At 10 yr the IPO adds about 0.01 for both tails. AMO alone 0.53 for slowdowns and 0.54 for rapid loss, and adds nothing to SIE. | Done |
| 16 | `linear_sie-indices_sie_dt1_one-year-ahead` | `09_interannual_check.py` | SIE at t−1, indices at t | September SIE at t | Linear regression | One year | None | R² 0.20, and 0.22 with indices. Pacific link r of −0.11 to −0.15. | Done |
| 17 | `logistic_sie-ipo_slowdown_dt1_observations` | `10_obs_baseline_predict.py` | Observed SIE and IPO | Y/N, 10 yr | Logistic trained on CESM2 | Window t+1 to t+10 | None | Rerun 29 December with the unfiltered IPO. Probabilities stay near the 0.17 base rate, 0.09 to 0.29, highest after the 2007 and 2012 lows. IPO alone is flat, 0.13 to 0.22. CNN vote share follows SIE at onset: 0.64 for 2007, 0.00 for 2006, 0.89 for 1990. | Done |
| 18 | The network from row 2, four explanation methods | `05b_xai_compare.py` | Map and SIE, network from row 2 | Y/N, 10 yr | CNN | Window t to t+9 | LRP-z, LRP alpha-beta, DeepTaylor, input times gradient | All four put 22 to 31% of relevance in the Arctic, which is 4% of the area | Rerun on the new row 2 network |
| 19 | No model. Event counts from the `dt0` and `dt1` labels | `09_event_stats.py` | Labels and CNN output | Events | None | Both windows | None | 239 events, mean length 2.9 yr | Done |

What was not run. Trend lengths of 4, 6, 7 and 9 years. Offsets beyond two years. Networks on the 3 and 5 year windows.

Runs that exist and stay out of this paper. Heat content ledgers, the Labe and Barnes heat content test, volume and thickness.

## Figures tied to experiments

Six main figures, all from files that already exist or need one regeneration. Experiment numbers refer to the table above.

### Main text

| Fig | Shows | File | Experiments | Status |
| --- | --- | --- | --- | --- |
| 1 | Slowdown definition. Member trends, the two windows, observed record. | `fig_1.pdf`, or `fig_S1.pdf` as it stands | Labels for 1 to 10 | `fig_1` needs the offset window. `fig_S1` already shows both windows. |
| 2 | The coupling. R² from the onset state for windows starting at t, t+1, t+2, for sea ice and global temperature, with the white-noise line. | `gmt_coupling_check.png` | 11 | Built |
| 3 | What the network looked at. Relevance composite beside occlusion by region. | `fig_2.pdf`, `fig_occlusion.pdf` | 1, 2, 18 | Built |
| 4 | Skill before and after the fix. CNN against logistic baselines on both label sets. | `fig_S5_cnn_sstmap-sie_slowdown_dt0_sie-frozen.pdf`, `fig_S5.pdf` | 6, 8, 10, and 9 if finished | Offset panel needs building. Leave out row 9 if it did not finish. |
| 5 | What adds skill on the corrected target. Extent, then each index at onset and averaged over the window, with residual maps. | `residual_analysis_linear_sie-then-indices_trend_dt1_w10.png` | 12 | Built |
| 6 | Both tails and shorter windows. Slowdowns and rapid ice loss events at 3, 5 and 10 years. | `rile_vs_slowdown.png` | 15 | Built |

Optional seventh. `obs_predict_oisst.png` from experiment 17, if you want observations in the main text. Otherwise it goes in the supplement.

### Supplement

| File | Shows | Experiments |
| --- | --- | --- |
| `fig_S1`, `fig_S2`, `fig_S4` | Definition, pooled spread and onset cap, label statistics | Labels |
| `fig_S3` | Forced response by forcing group | Preprocessing |
| `xai_compare_cnn_sstmap-sie_slowdown_dt0_sie-frozen.png` | Four attribution methods on one network | 18 |
| `fig_S6` to `fig_S9`, `fig_learning_curves` | Precision and recall, confusion matrices, metrics, training curves | 1, 8 |
| `fig_S10` | SST composites over all slowdowns and over correct ones | 1 |
| `event_stats_cnn_sstmap-sie_slowdown_dt1.png` | Event lengths and event-level hit rates | 19 |
| `fig_S17` | Window and threshold sweep, labelled as onset-inclusive | 14 |
| `residual_analysis_linear_sie-then-indices_trend_dt1_w3.png`, `residual_analysis_linear_sie-then-indices_trend_dt1_w5.png` | Experiment 12 at 3 and 5 years | 12 |
| `regression_cnn_sstmap-sie_trend_dt1.png` | CNN against regression on the slope | 13 |
| `interannual_check.png` | Pacific link by member and through time | 16 |
| `obs_predict_oisst.png`, `fig_S18` | Observations, and the two SST products | 17 |
| Table S1 | All network configurations with test skill | 1 to 9 |

### Dropped from this paper

`ohc_lb22_test.png`, `fig_ledger.pdf`, every `ohc_*` figure, `thickness_SEP*.png`, `fig_S15`, `fig_S19`, `tail_asymmetry.png`, and the v1 figures in `figures_old/`.

## Paper outline

Build it as a new file, `manuscript_aies/main_v3.tex`, copied from `main.tex` so the class, bibliography and figure macro carry over. The existing drafts stay untouched.

Working title. Predicting decadal slowdowns in Arctic sea ice decline from sea surface temperature: an onset coupling and what remains without it.

### 1. Introduction

- September extent has declined over the satellite era, and the decline is not steady.
- Forced response against internal variability. Decadal trends in one realization are dominated by internal variability.
- Slowdowns and rapid ice loss events are the two tails of the same trend distribution.
- The observed slowdown. September 20-year trends weakened from −1.47 to −0.23 million km² per decade between 1993 to 2012 and 2006 to 2025 (Blanchard-Wrigglesworth et al. 2026). They link it to summer circulation and cloud changes that are probably internal variability.
- Machine learning for decadal prediction, and the Labe and Barnes (2022) design we started from.
- Predictability against predictive skill, defined once here.
- What this paper does. Part I and Part II in one sentence each.

Figures. None.

### 2. Data

- CESM2-LE. 100 members, two forcing groups, forced response removed by group.
- September extent and the extent anomaly. JJA SST maps.
- SST indices. Arctic SST index, Niño 3.4, IPO, and the AMO after Trenberth and Shea (2006). That is the North Atlantic mean SST anomaly (0 to 60°N, 80°W to 0°) minus the global mean SST anomaly. Use the unsmoothed index, because the usual 10-year running mean is centered and would bring future years into the input.
- Observations. NSIDC Sea Ice Index, OISST v2.1, ERSSTv5.

Figures. None in the main text. `fig_S3` and `fig_S18` in the supplement.

### 3. Methods

One subsection per letter, so the reader can map any result to the table.

- 3.1 Targets (B). Trend anomaly, yes or no label at one standard deviation, window lengths, both tails.
- 3.2 Timing (D). Onset-inclusive and offset windows, and the lagged input.
- 3.3 Inputs (A). Maps, indices, extent anomaly.
- 3.4 Models (C). CNN, logistic regression, linear regression. Member-block splits, 45 networks, metrics.
- 3.5 Explainability (E). LRP, occlusion, and the three further attribution methods.

Figures. Fig 1. Table 1 is a short version of the experiment table. Supplement has `fig_S1`, `fig_S2`, `fig_S4` and Table S1.

### 4. Results I. The onset coupling

- 4.1 The arithmetic. A trend from year t contains year t. White noise alone gives R² of 0.25 for ten years.
- 4.2 In the model. Extent at onset gives 0.276, then 0.075 and 0.040 once the window moves one and two years. The same holds for global temperature.
- 4.3 In the network. The original CNN scored 0.72, with all of its skill in the Arctic part of the map, which pictures the ice edge. Four attribution methods agree on that region.
- 4.4 After the fix. On offset labels the CNN matches a one-variable logistic regression at about 0.62.

Figures. Fig 2, Fig 3, Fig 4. Supplement has `xai_compare_cnn_sstmap-sie_slowdown_dt0_sie-frozen`, `fig_S6` to `fig_S10`, learning curves, event statistics.

### 5. Results II. What gives predictive skill

- 5.1 The ice state. Extent at onset explains about 0.075 of the following decade’s trend. The Arctic SST index adds 0.002 because it measures the same thing.
- 5.2 Remote SST. With the unfiltered IPO, no index adds more than 0.008 to extent. The IPO adds 0.003, Niño 3.4 adds 0.005 and the AMO adds 0.008. The earlier IPO number of 0.027 came from the two-sided filter, which let in later years. The AMO alone scores 0.53 on the yes or no target and adds nothing to extent. On the yes or no target the IPO alone scores 0.56, below the ice state at 0.61. The earlier 0.66 came from the filtered IPO.
- 5.3 The full SST map adds nothing beyond the indices.
- 5.4 Averaging the indices over the target window adds about nothing. Call this descriptive, not a forecast.
- 5.5 Both tails and shorter windows. No Pacific index stands out at any window length once the IPO is unfiltered. Every score in the table sits between 0.51 and 0.66.
- 5.6 Observations, short. Model-trained predictors stay near the base rate and rise modestly after the 2007 and 2012 lows.

Figures. Fig 5, Fig 6, optional Fig 7. Supplement has the 3 and 5 year residual figures, the regression figure, the interannual check, and the sweep.

### 6. Discussion

- The coupling is known in biostatistics as mathematical coupling. It applies to any trend target that starts in the input year, including the design we inherited.
- Agreement between attribution methods is not evidence of a physical precursor. Occlusion and a state baseline have to come first.
- About one tenth of the coming decade is foreseeable from SST and extent in CESM2-LE. That is consistent with ice memory of one to three years in the perfect-model literature.
- Where the rest may lie. Summer circulation, as in Ding et al. (2017) and Blanchard-Wrigglesworth et al. (2026). We did not test this.
- Limits. One model. Its decadal trend variability is about twice the observed. Its Pacific link is weak and has the opposite sign to the 2007 to 2012 episode.
- Future work, from the ranked list at the end of this plan.

Figures. None.

### 7. Conclusions

- Keep the onset year out of the trend window.
- Score a state baseline before reading any attribution map.
- On a clean target, SST adds little to the ice state and the skill is small.

Figures. None.

## Two-day checklist

No new analysis. If a queued run did not finish, leave it out.

### Day 1 morning. Lock the inputs

**Step 1. Code changes first, on the laptop.** Every rerun below then happens once.

- [x] Switch the IPO to `ipo_unfiltered` in `load_climate_indices_jja` (`src/analysis/baselines.py`) and in `src/analysis/obs_predict.py`.
- [x] Add the AMO (Trenberth and Shea 2006) to `climate_indices.py` with `_area_mean_ensemble`. North Atlantic box 0 to 60°N, 80°W to 0°, minus the global mean, no smoothing. Add it to the indices that `load_climate_indices_jja` reads.
- [x] Commit, push, and pull on profx. This also brings the new figure names.
- [x] On profx, rerun `02_cesm2le_climate_indices.py` so the AMO file exists.

**Step 2. Start the network training, on profx, one screen each.** These run while you do step 3. Activate `arcticwatch` and set `LBL1` in each screen.

- [x] Experiments 7 and 8 finished in September. Nothing to rerun.
- [ ] Experiment 9. Training started 29 December. When it ends, run `bash scripts/run_postprocess.sh off1_pacific`.
- [ ] Experiment 2, rerun with the sea ice input working, under the new tag `cnn_sstmap-sie_slowdown_dt0`. Build the training files, then `run_retrain.sh`, then `run_postprocess.sh`.
- [ ] Experiment 13. Run the remaining splits and seeds with `04_cesm2le_cnn_regress.py --tag off1_aux --skip-existing`, or keep three splits and two seeds and state the count in the caption.

**Step 3. Rerun the regressions with the new indices, on profx.** Minutes each. Only after step 1.

- [ ] Experiments 10 and 12. These feed the right panel of Fig 4 and Fig 5.
- [ ] Experiment 6. This feeds the left panel of Fig 4.
- [ ] Experiments 15 and 17. These feed Fig 6 and the observations figure.
- [ ] Experiments 14 and 16, for the supplement.
- [ ] Experiment 9’s table of logistic scores was written with the old IPO if its training began before step 1. Run `LABELS=$LBL1 bash scripts/run_retrain.sh off1_pacific` once more after step 1. It reuses the trained networks and only rewrites the table.
- [x] Numbers for experiments 4 and 13 pulled. AUROC 0.69 and R² 0.103.

**Step 4. After the networks finish.**

- [ ] Experiment 18, the four explanation methods, on the new experiment 2 network. Find out first why this step failed in the September queue.
- [ ] Regenerate `fig_1` with the offset window, or decide to use `fig_S1` as Fig 1.
- [ ] Build Fig 3 and the left panel of Fig 4 from the new experiment 2. If that rerun failed, use experiment 1 in both and leave experiment 2 out of the paper.
- [ ] Build the offset panel of Fig 4 (`make_figure.py S5 --tag off1_aux --trend-offset 1`). Add experiment 9 only if it finished.
- [ ] Rebuild Fig 5 and Fig 6 from the step 3 reruns.
- [ ] Sync figures into `manuscript_aies/figures/`.
- [ ] Fill Table S1 from the `baselines_summary.md` files.
- [ ] Update the IPO numbers in the outline and in the experiment table.
- [ ] Optional. Launch the sector run so it finishes while you write. See “Sectors, if added” under Future work.

### Day 1 afternoon. Methods and Part I

- [ ] Copy `main.tex` to `main_v3.tex` and set the section headings from the outline.
- [ ] Data and Methods. Most of the text is in `manuscript/manuscript_v2.tex` section 2 and `main.tex` section 3.
- [ ] Results I. Reuse “The construction” and “Case study 1” from `main.tex`.
- [ ] Cut “Case study 2” and every heat content sentence.

### Day 2 morning. Part II and discussion

- [ ] Results II. Reuse section 3.1 of `manuscript_v2.tex`, without the heat content and volume sentences.
- [ ] Discussion and Conclusions from the outline bullets.
- [ ] Check every use of “predictability” against the definitions in Scope.

### Day 2 afternoon. Front matter and finish

- [ ] Introduction, then abstract and significance statement last.
- [ ] Supplement. Keep the listed figures, delete the rest, fix numbering.
- [ ] Add Blanchard-Wrigglesworth et al. (2026) to `references.bib`.
- [ ] Compile with no undefined references and no TODO markers left.
- [ ] Send to François and Zach.

## Future work

Ranked by how little work each needs. Each gets one sentence in the Discussion.

| Rank | Extension | What exists | Work left |
| --- | --- | --- | --- |
| 1 | Thickness and volume | Already run. Volume adds 0.012 and thickness patterns about 0.01 beyond extent. | None. Could be cited as “not shown”. |
| 2 | Upper-ocean heat content | Run for 100 and 300 m on 50 members. At most 0.013. | 700 m run. |
| 3 | Sector extent and sector-wise prediction | Concentration and cell areas in hand. Six sectors defined in `src/analysis/thickness.py`. | A mask argument in the extent function, new label files, a loop. Days. |
| 4 | Atmospheric circulation | Nothing in the current scripts. | Download, index construction, new experiments. Weeks. |

Ranked by scientific importance the order reverses. Circulation is the most likely home of the unexplained nine tenths, and sectors are the natural test of cancellation in the pan-Arctic number.

### Sectors, if added

One model and one input set, applied to each sector. This is future work unless the run finishes in time, in which case it becomes Fig 7.

- Sectors. The seven Arctic sectors of Koenigk et al. (2016), as used in Richaud et al. (2026). They are Barents and Kara Seas, Beaufort Sea, Central Arctic, Chukchi and Bering Seas, Greenland Sea, East Canadian Arctic, and Siberian Seas.
- Sector code. `https://forge.uclouvain.be/BenjaminRichaud/polarsectors`. It was written for the NEMO grid, so the masks need rebuilding on the CESM2 ice grid. I could not reach that site from this session.
- Model. The two-stage linear regression of experiment 12, plus the window check of experiment 11.
- Inputs. Sector ice state at onset, then the SST indices.
- Target. Trend of September sector ice area over t+1 to t+10. Area is safer than extent where September ice is sparse.
- Expect little signal in sectors that are nearly ice free in September, such as the Barents and Kara Seas and the Greenland Sea.

Steps. Build the seven masks. Add a mask argument beside the latitude threshold in `calculate_sea_ice_area`. Write one label file per sector. Loop experiments 11 and 12 over sectors.

### Circulation as predictor or as target

Both, in two separate experiments, and neither at onset.

- Circulation at onset carries no memory. Your early tests with Z200 and U200 as network inputs made the CNN worse.
- As a retrospective variable. Supply the realized summer circulation over the target decade and measure how much of the trend it describes. This is descriptive, not a forecast.
- As a target. Ask whether the ice and SST state at onset foretells that circulation.

Blanchard-Wrigglesworth et al. (2026) use 850 hPa heights, not 200 hPa. Their index is the projection of summer Z850 anomalies onto the regression pattern of Beaufort, Chukchi and East Siberian cloud cover on Z850. They state that the sources of this circulation variability are unknown, which is the opening for this extension.

I read that paper through its discussion section. Its figures and the last reference pages were not read.
