<!-- Markdown copy of the Claude Doc at https://claude.ai/artifact/VupfP7fMuc9KgMdu49NyjF, exported 2026-12-14. The Doc is the live version. -->
# Current paper checklist: Arctic sea ice slowdown manuscript

Dec 14, 2026 · @Lauren Hoffman

This is the list of what remains before the single Machine Learning: Earth paper can be submitted. It starts from the repository as it stood on 14 December 2026. The last recorded runs are from 16 September, so anything finished on profx since then can be ticked straight away.

## Where things live

Nothing below replaces these files. They stay as they are.

| What | Where |
| --- | --- |
| Full revision history, step results and run commands | `docs/REVISION_PLAN.md` |
| Story options and the two-paper decision of 15 September | `docs/STORY_OPTIONS.md` |
| Coupling literature and the decadal ML audit | `docs/LITERATURE_COUPLING.md`, `docs/LITERATURE_DECADAL_ML.md` |
| Heat content extraction plan | `docs/OHC_PLAN.md` |
| Figure inventory | `docs/FIGURES.md`, `manuscript/figures/STATUS.md`, `manuscript_aies/figures/STATUS.md` |
| Response to Zach's comments | `docs/ZL_RESPONSE.md` |
| Lessons-learned draft | `manuscript_aies/main.tex`, `supplement.tex` |
| Sea ice ledger draft | `manuscript/manuscript_v2.tex` |
| Onset coupling notebook | `book/onset_coupling.ipynb` |
| Research assessment for the follow-on study | `docs/ASSESSMENT_VARIABILITY_TO_PREDICTABILITY.md` |
| Second assessment and the comparison of the two | `docs/ASSESSMENT_SECOND_OPINION.md`, `docs/ASSESSMENT_COMPARISON.md` |
| This checklist | `docs/PAPER_CHECKLIST.md` |

The October decision was one paper for the Machine Learning: Earth focus collection, with the lessons learned folded in as a short section. No merged manuscript exists in the repository yet.

## Runs still pending

These are numbers the drafts already state or leave as a marked gap.

- [ ] Heat content to 700 m. Extract, then run the ledger (`run_ohc2.sh`). The draft abstract already claims this result.
- [ ] Decade-mean heat content ledger at 100 and 300 m, and the matching residual map.
- [ ] Extra-Arctic SST principal components, at onset and decade mean (`09_residual_analysis.py --sst-pcs`).
- [ ] Tail asymmetry numbers for slowdowns against rapid-loss decades (`09_tail_asymmetry.py`).
- [ ] Extra-Arctic network on offset labels (`off1_pacific`), then its row in the baselines figure.
- [ ] Full offset-label CNN runs (`off1`, `off1_aux`) through postprocess, then the observational vote fractions.
- [ ] Five-block medians and the MLP row for the Labe and Barnes predictor test (`lb22_cv`).
- [ ] Observations with the model's trend variability as the bar (`10_obs_baseline_predict.py --label-sigma model`).
- [ ] Sensitivity sweep regenerated on offset labels (`09_sensitivity_sweep.py --trend-offset 1`).
- [ ] Confirm whether the Pacific increment falls to about zero once volume is in the baseline. One note in the revision plan says it does.

## Analysis to add

These come from the two assessments. Each is small and uses data already on profx, except the circulation fields.

- [ ] Exact trend identity. Write the trend forecast as the weighted sum of state forecasts and show the skill by lead. Check that direct trend regression and weighted state forecasts agree.
- [ ] AR(1) null. Compute the expected skill of a delayed window from the fitted autocorrelation of September extent. State how much of the 0.075 it accounts for.
- [ ] Corrected hindsight run for the Pacific. Replace the decade mean with the mean plus within-window trend, and with the annual sequence under ridge. Fix these forms in advance.
- [ ] Timing check on the hindsight run. Use driver values that precede each ice state, and report the same-year version separately.
- [ ] Realized summer circulation as the hindsight variable. Download monthly SLP and Z500, build principal components north of 60°N, and add one bar to the ledger.
- [ ] Member-block bootstrap intervals on every R² and every increment in the ledger.
- [ ] Forced response from training members only, within each forcing group. Confirm the ledger does not move.
- [ ] Autoregressive baseline on extent history (two or three years) beside the single-year state.
- [ ] Set the smallest increment worth reporting. The second assessment proposes 0.05 with sensitivity at 0.02 and 0.10.

Not for this paper. Regional and seasonal targets, the Wyburn-Powell and Jahn reproduction, driver predictability and other models belong to the pilot in the assessment.

## Figures still to build

- [ ] Target figure regenerated with the offset window, with the tail histogram as the third panel.
- [ ] Ledger figure for sea ice. Ice state, indices, SST components, CNN, heat content by depth, onset against decade mean, plus the temperature panel (`make_figure` id `ledger_grl`).
- [ ] Residual correlation maps for SST and heat content, onset and decade mean (`maps_grl`).
- [ ] Sea ice case study as one three-panel figure. Relevance map, occlusion, skill against baselines on both label sets (`sie_case`).
- [ ] Temperature case study as one figure. Labe and Barnes predictor bars and the temperature ledger (`gmt_case`).
- [ ] Supplementary figures still on onset-inclusive labels regenerated on offset labels.
- [ ] Short-window residual figures for 3 and 5 years synced. The runs are done.
- [ ] Decide which figures survive the merge. Aim for five or six in the main text.
- [ ] Refresh both `STATUS.md` files after the queue finishes.

## Text and framing

- [ ] Create the merged manuscript in the journal's template. Lead with the coupling result, then the ledger, with the lessons learned as one short section.
- [ ] Check the Machine Learning: Earth length, figure and data-availability rules, and the focus collection deadline.
- [ ] Move the trend identity and the AR(1) null into the methods, with the derivation in an appendix.
- [ ] Call the decade-mean and circulation runs descriptive upper-bound diagnostics, not forecasts and not causal shares.
- [ ] Remove the 700 m and decade-mean heat content claims from the abstract until the runs are in.
- [ ] Port the supplementary methods text still marked as to port. Labels, splits, observational products, baselines table.
- [ ] Position against Wyburn-Powell and Jahn (2024, 2026), Blanchard-Wrigglesworth and Ding (2019), Tietsche et al. (2016) and Patterson et al. (2026).
- [ ] Keep the observed-slowdown papers described as studies of the recent pause, not as decadal slowdown mechanisms.
- [ ] Write "linear trend" or "ordinary least squares" in full.
- [ ] Agree the Labe and Barnes paragraph with Zach, and add the Climate Central internal-review sentence.
- [ ] Circulate to François and Zach.

## Literature checks before any novelty claim

- [ ] Forward citation search on Labe and Barnes (2022) and on Wyburn-Powell and Jahn (2024) in Web of Science or Scopus. Neither assessment could run one.
- [ ] Open the two papers that could not be read. Climate Dynamics 2025 (s00382-025-07623-w) and npj Climate and Atmospheric Science 2026 (s41612-026-01438-0).
- [ ] Read Patterson et al. (2026) in full for its target window and baselines.
- [ ] Read Tietsche et al. (2016) in full for the experiment design.
- [ ] Check a standard text (von Storch and Zwiers, Wilks) for the trend-window coupling before writing that it is absent from the climate literature.
- [ ] Check the memory-discrepancy paper (doi 10.1029/2020GL091784) and cite it beside Blanchard-Wrigglesworth and Bushuk (2019).
- [ ] Confirm titles, pages and DOIs flagged as from memory in section H of the assessment.

## Submission and housekeeping

- [ ] Archive the code on Zenodo and put the DOI in the data statement.
- [ ] Delete or sync `configs/model.py` and `configs/training.py`, which describe a network that was never trained.
- [ ] Confirm the NSIDC Sea Ice Index version and cite it.
- [ ] Units consistent throughout. Trends in the code are per year and the text quotes per decade.
- [ ] Colour-blind-safe palette in every figure.
- [ ] Add Zach's affiliation and ORCID. Confirm author order.
- [ ] Final compile of main text and supplement with no undefined references.
