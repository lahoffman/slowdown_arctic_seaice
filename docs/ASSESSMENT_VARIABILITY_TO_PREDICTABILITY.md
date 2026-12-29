<!-- Markdown copy of the Claude Doc at https://claude.ai/artifact/1ZcVPLrB6iMQvEemKwVz7m, exported 2026-12-14. The Doc is the live version. -->
# From variability to predictability: research assessment for Arctic sea ice

Dec 14, 2026 · @Lauren Hoffman

## A. Executive summary

Do not pursue the study as proposed. Pursue a narrower version, gated by a six to eight week pilot. The proposed design would spend a year reproducing, for September pan-Arctic ice in CESM2-LE, a result the slowdown project already holds.

**What is already known from our own work.** Once the onset year is out of the trend window, the ice state explains about 9% of the following decade's September trend. The IPO adds about 2.5%. Sea surface temperature, heat content to 300 m and thickness patterns add about 1% or less. Realized decade-mean Pacific indices add at most 1%. For this predictand there is no puzzle of local dominance. Almost nothing is foreseeable, and the Pacific does not drive the target in this model.

**What the literature already establishes.** Local memory of one to three years through thickness. Decadal skill confined to winter Atlantic sectors through ocean heat. A weak, nonstationary and model-dependent Pacific link. Summer circulation as the main driver of September variability. A dynamical known-future-driver experiment at seven-month lead.

**What was not found.** A matched, out-of-sample comparison of information available at initialization against information available in hindsight, conditional on the local state, at multi-year leads. Also not found is any test of whether published mode-based skill at 2 to 20 years survives a local-state baseline.

**Strongest potential contribution.** A reconciliation. Wyburn-Powell and Jahn (2024) report skill from climate modes at leads of 4 to 20 years with no ice-state input. We find almost none once the ice state is included. Showing where and why those two results part, by region, season, lead and model, is a distinct and citable result whichever way it falls.

**Greatest threats to novelty.**

1. Our own manuscript. The pan-Arctic September ledger is done apart from the atmosphere.
2. A predictable answer. Realized circulation will probably explain a large share, which restates the wind-nudging literature and Tietsche et al. (2016).
3. Conjunctive novelty. Each ingredient exists. The contribution has to be the result, not the framework.
4. One model with twice the observed decadal trend variability and a Pacific link of the wrong sign.
5. Two papers that could not be opened and a forward citation search that could not be run.

**Recommendation.**

1. Finish the current manuscript first. Add realized circulation and a corrected retrospective specification for the Pacific. That closes RQ4 and most of RQ1 for the pan-Arctic case.
2. Run the pilot in section F. Its centerpiece is a reproduction of the Wyburn-Powell and Jahn setup with the ice state and one-sided information added step by step.
3. Decide on the written criteria in F3. Expand to two or three more large ensembles, fold the result into the current paper, or stop.

One caution on our own result. The retrospective run used decade-mean indices, which cannot see a trend in the driver inside the window. The near-zero retrospective gap should be treated as provisional until that is rerun.

## What we have already done

The slowdown project has already run a first version of most of the proposed framework in CESM2-LE, for one predictand. The predictand is the 10-year linear trend of September pan-Arctic extent, relative to the forced response. The numbers below come from `docs/REVISION_PLAN.md`, `docs/STORY_OPTIONS.md` and `manuscript/manuscript_v2.tex` in the `slowdown_arctic_seaice` repository, as recorded through 16 September 2026. Skill is test R² on held-out member blocks (median of nine splits) unless stated.

| Result in hand | Number | Proposed item it already answers |
| --- | --- | --- |
| Onset year inside the trend window inflates skill | R² of trend on SIE(t) is 0.276 for window t to t+9, 0.075 for t+1 to t+10, 0.040 for t+2 to t+11. White noise gives 0.25, 0, 0. | Section 7.3 coupling, first half of RQ4 and H8 |
| Ice state at onset (M0, scalar version) | SIE 0.075 (range 0.003 to 0.104). September volume alone 0.078. March volume alone 0.067. SIE plus volume 0.087. | H1 mean reversion, H2 ice memory |
| Thickness pattern at onset | SIE plus 20 thickness PCs at most 0.10. Sector thickness at most 0.09. | H2, spatial thickness distribution |
| Remote Pacific state at onset (M1 minus M0) | IPO +0.027. Niño 3.4 +0.005. Arctic SST index +0.002. | Accessible remote information A, for Pacific modes |
| Realized decade-mean Pacific indices and SST (M2 minus M1) | At most +0.006 to +0.010. Residual correlation with decade-mean SST is faint, with absolute r near 0.1. | Retrospective gap G, for Pacific modes. G is near zero. |
| Upper-ocean heat content at onset, 100 m and 300 m, eight regions, 50 members | At most +0.013 (Labrador and Baffin). Barents and Kara +0.007. A 20-PC map overfits (−0.03). | H3 ocean memory, for this target |
| SST field beyond indices | CNN on the full JJA map reaches AUROC 0.62 against 0.61 for a one-variable logistic regression. SIE plus IPO reaches 0.68. Occlusion places all CNN skill in the Arctic. | Whether Arctic SST is a proxy for the ice state. It is. |
| Interannual check | Year-ahead SIE persistence R² 0.20, and 0.22 with Pacific indices. Per-member r of JJA Niño 3.4 or IPO with September SIE is −0.11 to −0.15. The sign is opposite to the observed 2007 to 2012 episode. | H7 model representation, Pacific bridge strength |
| Same ledger for global-mean temperature | GMT state 0.019. OHC100 adds +0.07 as a map and +0.05 as the tropical Pacific box. IPO adds +0.09. | Positive control. The method finds ocean memory where it exists. |
| Observations | CESM2-trained predictors sat below the 0.17 base rate through the 2005 to 2010 onsets. CESM2 decadal trend variability is about twice the observed. | H7 |
| Robustness | Stable for windows of 8 to 15 years and twelve slowdown definitions. Smoothed-biomass members are more predictable by about 0.05 AUROC. | Section 9 sensitivity |

Three conclusions follow from results already in hand.

1. The headline premise of the new proposal is not supported for this predictand. The proposal expects a large retrospective gap G and a small accessible part A for remote modes. In CESM2-LE both are small for Pacific modes and September pan-Arctic decadal trends. Knowing the decade-mean future Pacific does not help. That run could not see a trend in the driver inside the window, so the result is provisional (section E2).
2. H1 and H8 are largely settled for this target. About three quarters of the apparent ice-state skill was arithmetic. The surviving 0.075 decays to 0.040 with one more year of offset, which is the signature of short memory.
3. H2 and H3 are answered in the negative for decadal trends. Volume, thickness patterns and upper-ocean heat add about 0.01 beyond extent.

The companion paper Hoffman, Massonnet and Sticker (2025) already covers lead-dependent prediction of the September extent state at 1 to 10 year lags, with ice-based predictors.

### What has not been done

- Realized atmospheric circulation over the target decade (Z500, SLP, winds) as the M2 variable. The drafts name this as the likely home of the unexplained 89% but never test it.
- Atlantic and atmospheric modes. AMV, NAO, AO, the Arctic Dipole and AMOC were not in the ledger.
- Regional and seasonal predictands. The Pacific-sector target (step 8.3) was dropped. Winter and Atlantic-sector ice were never tested.
- The predictability of each mode from its own initial state.
- Any model other than CESM2.
- Delayed trend windows beyond a two-year offset, and state targets with ocean predictors.
- A formal unique versus shared partition. One note in the revision plan suggests the Pacific increment falls to about zero once volume is in the baseline. That bears directly on H5 and should be confirmed.

Two items in the GRL draft are still marked as pending. They are the 700 m heat content ledger and the decade-mean heat content numbers. The draft abstract already states both as results.

## B. Literature review

The literature already separates what drives Arctic sea ice variability from what predicts it, but it does so in pieces and under other names. No study was found that scores the two against each other in one out-of-sample framework at multi-year leads. Read levels for every source are listed in section H.

### B1. Drivers of realized variability

Summer atmospheric circulation is the best-supported driver of September variability about the trend. [Ding et al. (2017)](https://doi.org/10.1038/nclimate3241) attribute up to 60% of the September decline since 1979 to summer circulation. Wind-nudged CESM1 runs put the unforced circulation share of the decline at about 30% ([Ding, Schweiger and Baxter 2022](https://doi.org/10.1175/JCLI-D-21-0893.1)) or 20 to 25% ([Roach and Blanchard-Wrigglesworth 2022](https://doi.org/10.1029/2022GL097884)). The numbers are contested. In three CESM2 members with preindustrial forcing, winds nudged to reanalysis capture only 12% of observed interannual September extent variability ([Gilbert et al. 2025](https://doi.org/10.1088/2752-5295/ae11cb)).

Remote ocean modes act mostly through that atmospheric bridge. A tropical Pacific pacemaker recovers 30 to 40% of the observed 2007 to 2012 response, and the free-running model has the opposite phase ([Baxter et al. 2019](https://doi.org/10.1175/JCLI-D-18-0783.1)). In AMV and PMV pacemaker runs the ocean heat flux changes are mostly a response, and the modes alter pan-Arctic area by only a few percent ([He et al. 2024](https://doi.org/10.1175/JCLI-D-23-0520.1)). [Zhang (2015)](https://doi.org/10.1073/pnas.1422296112) is the classic retrospective regression. Atlantic and Pacific heat transport and the Arctic Dipole explain about 56% of 30-year low-pass summer extent in a GFDL control run, in sample.

The Pacific link is nonstationary and model dependent. It appears only in some 40-year windows of CMIP5 control runs ([Bonan and Blanchard-Wrigglesworth 2020](https://doi.org/10.1029/2019GL085666)). Only 3 of 240 large-ensemble members reproduce the observed sign ([Topál et al. 2020](https://doi.org/10.1175/JCLI-D-19-0803.1)). Models also understate the sensitivity of Arctic climate to circulation ([Topál and Ding 2023](https://doi.org/10.1038/s41558-023-01698-1)). The CESM1 result that IPO phase shifts ice-free timing ([Screen and Deser 2019](https://doi.org/10.1029/2018GL081393)) is not reproduced in seven of eight large ensembles ([Wyburn-Powell and Jahn 2026](https://doi.org/10.5194/tc-20-7013-2026)). Our own CESM2-LE check agrees with this picture. The bridge is weak and has the model sign.

### B2. Initial-value predictability and memory reservoirs

Pan-Arctic summer extent is predictable from its initial state for one to three years. Area is continuously predictable for 1 to 2 years and volume for 3 to 4 years, with forcing dominant beyond about 3 years ([Blanchard-Wrigglesworth, Bitz and Holland 2011](https://doi.org/10.1029/2011GL048807)). Four models in the APPOSITE set agree on a limit near 3 years ([Tietsche et al. 2014](https://doi.org/10.1002/2013GL058755)). Thickness is the carrier. Summer-to-summer reemergence comes from thickness anomalies ([Blanchard-Wrigglesworth et al. 2011](https://doi.org/10.1175/2010JCLI3775.1)). Thick-ice area and volume are the best predictors of September area beyond two months ([Chevallier and Salas-Mélia 2012](https://doi.org/10.1175/JCLI-D-11-00209.1); [Ordoñez et al. 2018](https://doi.org/10.1175/JCLI-D-18-0348.1)). Correct thickness initialization halves September error from July starts but makes no difference after about 8 months ([Day, Hawkins and Tietsche 2014](https://doi.org/10.1002/2014GL061694)).

Two caveats matter for design. Thickness-based predictability is nonstationary and peaks near 2010 in CESM1-LE ([Holland et al. 2019](https://doi.org/10.1175/JCLI-D-19-0034.1)). Models are also more persistent than observations, so model-derived predictability is probably biased high ([Blanchard-Wrigglesworth and Bushuk 2019](https://doi.org/10.1007/s00382-018-4461-3)).

Multi-year to decadal skill is real but lives in winter and in the Atlantic sector. Initialized predictions and statistical models give skill at leads up to a decade for winter Atlantic-sector extent through ocean heat transport ([Yeager et al. 2015](https://doi.org/10.1002/2015GL065364); [Årthun et al. 2017](https://doi.org/10.1038/ncomms15875); [Tian et al. 2021](https://doi.org/10.5194/gmd-14-4283-2021)). The newest entry applies average predictability time analysis to winter Atlantic-sector concentration and finds AMOC-linked modes predictable for 2 to 4 years ([Li et al. 2026](https://doi.org/10.1038/s43247-026-03811-6)). It excludes summer, Pacific modes and thickness. September pan-Arctic ice at multi-year leads is far less covered. Our result that upper-ocean heat adds nothing for September decadal trends is consistent with this seasonal and regional split.

### B3. Known-future-driver experiments

The closest existing analogue of the proposed M2 experiment is dynamical and seasonal. [Blanchard-Wrigglesworth and Ding (2019)](https://doi.org/10.1175/JCLI-D-19-0088.1) compare free perfect-model forecasts with forecasts whose remote atmosphere is nudged to the true future. Nudging the tropics and midlatitudes to 55°N improves 7-month September area skill by about 25%. Nudging the tropics alone gives no significant gain. They conclude that about three quarters of September forecast error is local. [Tietsche, Hawkins and Day (2016)](https://doi.org/10.1175/JCLI-D-15-0421.1) partition irreducible uncertainty and find that atmospheric heat flux dominates Arctic-wide to about one year, with ocean flux important regionally.

Wind-nudging and pacemaker runs supply the realized driver but report an attribution fraction. None scores the known-driver case against an initial-state-only forecast at multi-year lead. Outside sea ice, the statistical version of the idea exists. [Lenssen et al. (2020)](https://doi.org/10.1175/WAF-D-19-0235.1) use known-ENSO models as an upper bound for ENSO-based precipitation forecasts. [Vannitsem (2023)](https://doi.org/10.1088/2632-072X/ad04e8) defines perfect teleconnection predictability as the skill ceiling set by teleconnection strength.

### B4. Predictable components and formal frameworks

The formal machinery for separating predictable from unpredictable variability is mature. Predictable component analysis dates to [Schneider and Griffies (1999)](<https://doi.org/10.1175/1520-0442(1999)012%3C3133:ACFFPS%3E2.0.CO;2>). [DelSole and Tippett (2018)](https://doi.org/10.1007/s00382-017-3939-8) split total predictability into forced and initial-value parts. State-dependent value of initialization has been mapped in CESM-DPLE ([Christensen et al. 2020](https://doi.org/10.1175/JCLI-D-19-0571.1)). A commonality-type overlap of R² has been used to attribute precipitation forecast skill to ENSO ([Zhao et al. 2021](https://doi.org/10.5194/hess-25-5717-2021)). Partial information decomposition has been applied to ENSO and the Indian Ocean Dipole as monsoon predictors ([Pothapakula et al. 2020](https://doi.org/10.5194/esd-11-903-2020)). Linear inverse models have ranked which variables add sea ice forecast skill at monthly leads ([Brennan et al. 2023](https://doi.org/10.1029/2022GL101656)).

No paper was found that writes sea ice skill as teleconnection strength times driver predictability. That is a not-found result, not a proof of absence.

### B5. Causal and conditional tools applied to sea ice

[McGraw and Barnes (2018)](https://doi.org/10.1175/JCLI-D-17-0334.1) make the case that lagged regression misleads when the target has memory. [Kretschmer et al. (2021)](https://doi.org/10.1175/BAMS-D-20-0117.1) set out causal network analysis for teleconnections. Applications to sea ice as the predictand are few. Liang and Kleeman information flow in the EC-Earth3 large ensemble tested only the Arctic Oscillation and found no link ([Docquier et al. 2022](https://doi.org/10.1029/2021GL095892)). No unique versus shared partition of remote modes against the local ice and ocean state was found.

### B6. Explanation versus prediction, and trend targets

[Shmueli (2010)](https://doi.org/10.1214/10-STS330) shows that explanatory and predictive modeling differ at every step and that explanatory power does not imply predictive power. Her explanatory models test causal theory. A retrospective regression on realized indices is neither causal explanation nor prediction. It is a description, and the document uses that word.

The hazard in predicting a trend from the state at its start is established in biostatistics as mathematical coupling. It was not found in the climate trend-prediction literature. [Labe and Barnes (2022)](https://doi.org/10.1029/2022GL098173) use an onset-inclusive window with no state baseline. [Patterson et al. (2026)](https://arxiv.org/abs/2610.16584) predict rapid ice loss onset within 5 years from thickness, heat content and extent across six large ensembles, with a forward running mean to avoid leakage but no persistence baseline. [England et al. (2025)](https://doi.org/10.1029/2025GL116175) note that members with a pause carry more ice and then lose it faster, which is the same initial-anomaly effect.

### B7. Unresolved questions

1. How much of multi-year sea ice variability is explained by realized circulation and realized ocean modes, and how much of that is knowable at initialization, by region and season.
2. Whether skill attributed to climate modes at 2 to 20 year leads survives a local-state baseline and one-sided filtering.
3. Whether the Pacific contribution, where present, is already encoded in thickness and volume.
4. Why CESM1 and CESM2 disagree on how much variability winds explain.

## C. Novelty assessment

The combination named in the brief is a defensible gap in the literature, but most of it is no longer a gap in our own work. No published study matches retrospective and prospective information for multi-year sea ice variability conditional on the local state. Our slowdown analysis already does so for one predictand and finds both the accessible and the retrospective ocean contributions near zero.

### C1. Comparison with Wyburn-Powell and Jahn (2024)

Source read. Accepted manuscript on NSF PAR, main text and supplement, through a fetch tool that returns a digest. Wording should be rechecked against the PDF before quoting.

| Question | Wyburn-Powell and Jahn (2024) | Proposed study and results in hand |
| --- | --- | --- |
| Predictand | Regional mean September concentration in seven MASIE regions. One region, one month and one lead per model. | Pan-Arctic September extent so far. Regional targets not yet run. |
| Low-frequency isolation | Linear detrend over 1920 to 2014, then a 2-year low-pass filter. Filter type is not stated. | Forced response removed by forcing-group ensemble mean. No filter. |
| Post-initialization information in the filter | Cannot be settled from the paper. The IPO input is a 13-year low-pass CVDP index. If that filter is centered, the index at the input year contains later years. This is an inference to verify against CVDP documentation. | Predictors at year t, target window t+1 onward. |
| Climate indices | AMO, NAO, Atlantic Niño, Niño 3.4, PDO, NPO, PNA, IPO, plus global summer air temperature. One value at year t minus lag. | Niño 3.4, IPO and an Arctic SST index so far. |
| Local Arctic variables | None. The paper states the networks have no knowledge of the initial sea ice state. | Extent, volume, thickness patterns, SST, heat content to 300 m. |
| Persistence | Lagged autocorrelation of the same filtered regional series. A separate benchmark, not a covariate. | Ice state is the stage-one regression. Every other predictor is scored on what it adds. |
| Thickness and subsurface ocean | Not used. | Used. |
| Explained versus predicted | Not separated conceptually. Skill is validation correlation on held-out members relative to persistence. The headline is up to 60% of observed low-frequency variability explained at 5-year lead. | Separated by design. |
| Predictability of the indices | Not quantified. Slow IPO and AMO variation is given as a qualitative argument. | Proposed, not yet done. |
| Conditional predictive information | Not assessed. | Done for the Pacific. Not done for Atlantic or atmospheric modes. |
| Realized future information | Not used. | Done for decade-mean Pacific indices and SST. |
| Train and test split | By ensemble member, 75, 15 and 10% within each large ensemble. Multi-model sets of 42 and 8 models. | By member blocks, nine splits. |
| Overlapping windows and autocorrelation | Not addressed in the text read. | Member-block splits. Block bootstrap still to add. |
| Conclusions that bear on our questions | Modes give skill at 4 to 20 year leads. IPO dominant, positive with concentration to about 15 years, with sign disagreement across models and members. | In CESM2-LE the IPO adds about 0.025 of decadal trend variance beyond the ice state. |

The two sets of results are in tension. Wyburn-Powell and Jahn report useful skill from modes at leads of 4 to 20 years. We find almost none for pan-Arctic decadal trends once the ice state is in the baseline. The differences that could reconcile them are the regional target, the filtered single-year predictand, correlation rather than R², the absence of a local-state covariate, and possible two-sided filtering. Their own follow-up finds the IPO effect on ice-free timing is not robust across eight large ensembles ([Wyburn-Powell and Jahn 2026](https://doi.org/10.5194/tc-20-7013-2026)). That paper conditions on extent only.

### C2. Literature-overlap matrix

| Study | Predictand and timescale | Information at initialization | Local-state baseline | Retrospective versus prospective | Predictable part separated | Trend versus long-lead state | Overlap | Remaining difference |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| [Wyburn-Powell and Jahn 2024](https://doi.org/10.1175/JCLI-D-23-0326.1) | Filtered regional September concentration, 2 to 20 years, CMIP6 | Nine indices at one lag | Persistence as separate benchmark. No thickness or ocean. | No | No | No | High on RQ1 | No conditioning, no realized-future input, no mode predictability |
| [Wyburn-Powell and Jahn 2026](https://doi.org/10.5194/tc-20-7013-2026) | Ice-free timing and extent trajectory, eight large ensembles | IPO phase at matched extent | Extent only | No | No | No | Medium on H7 | One mode, no thickness, no skill partition |
| [Screen and Deser 2019](https://doi.org/10.1029/2018GL081393) | Ice-free timing, CESM1-LE | IPO phase at matched extent | Extent only | Partly. Reports year-0 IPO against the later IPO trend. | No | No | Medium | One model, one mode |
| [Blanchard-Wrigglesworth and Ding 2019](https://doi.org/10.1175/JCLI-D-19-0088.1) | September area, 7 months, perfect model | Full model state | Full state by construction | Yes, dynamically. Free against nudged remote atmosphere. | No | Not applicable | High on the M2 concept | Seasonal lead only, atmosphere regions not modes, one base state |
| [Tietsche et al. 2016](https://doi.org/10.1175/JCLI-D-15-0421.1) | Arctic sea ice and upper-ocean heat, seasonal to interannual, idealized ensembles | Full model state | Full state | Diagnoses unpredictable flux contributions | Yes, as irreducible uncertainty | No | Medium | No remote modes, no statistical nesting |
| Wind-nudging and pacemaker runs ([Ding et al. 2022](https://doi.org/10.1175/JCLI-D-21-0893.1), [Roach and Blanchard-Wrigglesworth 2022](https://doi.org/10.1029/2022GL097884), [Gilbert et al. 2025](https://doi.org/10.1088/2752-5295/ae11cb), [Baxter et al. 2019](https://doi.org/10.1175/JCLI-D-18-0783.1), [He et al. 2024](https://doi.org/10.1175/JCLI-D-23-0520.1)) | Observed September trends and interannual variability | Realized winds or SST imposed | None | Retrospective only | No | No | Medium on G | Attribution fraction, never scored against an initial-state forecast |
| [Zhang 2015](https://doi.org/10.1073/pnas.1422296112) | 30-year low-pass summer extent, control run | Heat transports and Arctic Dipole at 1 to 2 year lead | None | Retrospective, in sample | No | No | Low to medium | Explanatory regression only |
| [Li et al. 2026](https://doi.org/10.1038/s43247-026-03811-6) | Winter Atlantic-sector concentration, 1 to 10 years, SPEAR | Initialized hindcasts | Not a statistical baseline | No | Yes, by average predictability time | No | Medium on predictable modes | Winter Atlantic only, no Pacific, no thickness, no upper bound |
| [Patterson et al. 2026](https://arxiv.org/abs/2610.16584) | Rapid ice loss onset within 5 years, six large ensembles | Thickness, heat content, prior extent | Local state is the model. No persistence baseline. | No | No | No | Medium on H2 and H3 | No modes, classification target |
| [Hoffman, Massonnet and Sticker 2025](https://doi.org/10.1029/2025JH000669) | September extent state, lags 1 to 10 years, CMIP6 | Ice-state predictors | Persistence | No | No | State targets by design | High on M0 | No remote predictors, no M1 or M2 |
| [Labe and Barnes 2022](https://doi.org/10.1029/2022GL098173) | Decadal global temperature trend slowdown, CESM2-LE | Heat content map at the first year of the window | IPO logistic only | No | No | No | High on RQ4 as the case study | Global temperature, onset-inclusive window |
| [Lenssen et al. 2020](https://doi.org/10.1175/WAF-D-19-0235.1) | Seasonal precipitation | ENSO state, known or forecast | Climatology | Yes. Known-ENSO as upper bound. | Yes | Not applicable | High on method, none on subject | Seasonal precipitation |
| Our slowdown analysis, in preparation | Decadal trend of September pan-Arctic extent, CESM2-LE | Ice, ocean and Pacific state at onset | Extent, volume, thickness, heat content | Yes, for Pacific indices and SST | No | Offset windows of 1 and 2 years | Very high | One predictand, one model, no atmosphere, no Atlantic |

### C3. Classification of proposed contributions

| Proposed contribution | Classification | Basis |
| --- | --- | --- |
| Local state dominates pan-Arctic September prediction at 1 to 3 years | Already established | Section B2, and our own 2025 paper |
| Thickness and volume as the memory carrier | Already established | Section B2 |
| Pacific teleconnection is weak, nonstationary and model dependent | Already established | Section B1 |
| Ocean memory matters for winter Atlantic ice, not September pan-Arctic ice | Already established in outline | Section B2. Our heat content null adds a quantified September case. |
| Onset-inclusive trend windows inflate skill | Potentially novel in climate, already ours | In the Machine Learning: Earth manuscript. Not a contribution of a new study. |
| Delayed trend windows to separate short memory from decadal-lead skill | Incremental extension | Offsets 1 and 2 already run. A full lead by window grid adds detail, not a new finding. |
| Matched M0, M1, M2 ledger for pan-Arctic September in CESM2 | Insufficient as a new study | Done for the ocean. Adding the atmosphere completes the current manuscript. |
| The same ledger with realized atmospheric circulation as the M2 variable | Potentially novel | No statistical equivalent found at multi-year lead. Dynamical precedent at 7 months. |
| The ledger across regions, seasons and models, with mode predictability quantified | Strong candidate | No study found. Explains why modes appear skillful in one paper and not in ours. |
| Skill written as teleconnection strength times mode predictability | Potentially novel in application | Concept exists in seasonal forecasting. Not found for sea ice. Not-found is not proof. |
| Unique versus shared partition of remote and local predictors | Potentially novel | No sea ice application found. Method is standard. |
| Granger-style conditional skill | Incremental extension | Standard method. Nested out-of-sample comparison already does this. |

### C4. Verdict on the stated gap

Confirmed overlap. The explanatory side, the local memory side, the model dependence of the Pacific link and the known-driver concept all exist separately.

Possible overlap that could not be resolved. A 2025 Climate Dynamics paper on Granger causality and Arctic sea ice and a 2026 npj paper surfaced in searches but could not be opened. A conference abstract applies transfer entropy between sea ice and eight indices. Citing papers of Wyburn-Powell and Jahn (2024) could not be listed.

The gap is real but narrow, and the pan-Arctic September version of it would mostly reproduce a null we already hold. The defensible study is the regional, seasonal and multi-model version, with the atmosphere included.

## D. Revised scientific framework

The question should move from why the local state dominates to where and when it does not. The first is answered for September pan-Arctic ice. The second is open and has a published claim to test against.

### D1. Overarching question

For which Arctic sea ice predictands, by region, season and timescale, does the realized evolution of the atmosphere and ocean explain variability that the initial state cannot foretell, and how much of that gap is set by the predictability of the drivers themselves?

### D2. Objectives

1. Complete the information ledger for September pan-Arctic ice in CESM2-LE by adding realized atmospheric circulation as the retrospective variable. This finishes the current manuscript. It is not a new study.
2. Test whether multi-year skill attributed to climate modes survives conditioning on the local state and one-sided information. Reproduce the Wyburn-Powell and Jahn setup in CESM2-LE, then add the ice-state covariate, out-of-sample R² and causal filtering one at a time.
3. Map the ledger across regions and seasons and close the chain from mode predictability to sea ice skill. Extend to other large ensembles only if objective 2 or 3 shows a contrast.

### D3. What changes from the original proposal

- RQ4 leaves the new study. The trend-window result belongs to the current manuscript. A lead by window grid can be one supplementary figure.
- RQ2 narrows. Volume, thickness patterns and upper-ocean heat add about 0.01 for decadal September trends. Their role should be tested where the literature says they matter, at 1 to 3 year leads and in winter Atlantic sectors.
- The atmosphere enters as a first-class retrospective variable. The original design had it only as a predictor group at initialization, where it carries no memory.
- Predictands become states and forward means at stated leads. Trends are kept as a secondary view.
- Retrospective models are called descriptive. Neither they nor Granger-style contrasts are read as causal.

### D4. Competing hypotheses

| Hypothesis | Existing evidence | Tested already | Experiment | Confounders | Supports or challenges | Mechanism runs needed |
| --- | --- | --- | --- | --- | --- | --- |
| H1 Mean reversion | Relaxation of extent anomalies in 1 to 2 years | Yes. Extent at onset gives 0.075, and the Arctic SST index adds 0.002. | Add an AR(2) or AR(3) baseline on extent history | Forced-response error mimics persistence | Supported if SST adds nothing beyond extent history | No |
| H2 Ice memory | Volume predictable 3 to 4 years. Thick-ice area predicts September. | Yes for decadal trends. Volume adds 0.012. Thickness PCs add about 0.01. | State targets at leads 1 to 5 with volume and thick-ice area. Use mean thickness over ice-covered area. | Collinearity with extent. Thickness predictability peaks near 2010. | Supported at short lead if volume adds at least 0.05 at leads 1 to 3 | No |
| H3 Ocean memory | Strong for winter Atlantic ice. Weak for September. | Yes for September trends to 300 m. The 700 m run is pending. | Winter Barents and Greenland Sea targets with heat content and transport | Only 50 members have ocean output in the cloud store | Supported regionally if heat content adds at least 0.05 in winter Atlantic sectors and near zero in September | For pathway claims, yes |
| H4 Unanticipated remote variability | Pacemaker and nudging runs show realized drivers matter | Yes for Pacific SST. Realized decade-mean indices add at most 0.01. Not tested for circulation. | M2 with realized summer Z500, SLP and wind indices | Circulation partly responds to ice loss | Supported if G for circulation is at least 0.2 and its own predictability is near zero | To assign direction, yes |
| H5 Integration into local state | Plausible from thickness response to winds | Partly. One note suggests the Pacific increment vanishes with volume in the baseline. | Regress volume at t on mode history over t−5 to t−1. Commonality of mode history and volume. | Shared forced signal | Supported if shared information exceeds unique mode information | No |
| H6 Regional cancellation | Modes give opposite-signed regional responses | No. The Pacific-sector target was dropped. | Repeat the ledger per MASIE region | Small regions are noisier | Supported if regional A or G exceeds pan-Arctic values by a factor of two or more | No |
| H7 Model representation | Sign and strength of the Pacific link vary across models. CESM2 trend variability is twice observed. | Partly, within CESM2 | Repeat in other large ensembles. Relate A to teleconnection strength and mode predictability. | Ensemble size, different forcing | Supported if between-model spread in A tracks teleconnection strength | Not for the statistical claim |
| H8 Trend-window effects | Coupling derived and measured | Yes. 0.276 falls to 0.075 and 0.040 with offsets of 0, 1 and 2 years. | Lead by window grid as a supplementary figure | None beyond sample size at long leads | Settled for the 10-year window | No |

## E. Experimental design

The design is a nested out-of-sample ledger with three information sets, run per predictand, with uncertainty on every increment and two positive controls.

### E1. Definitions

```latex
\begin{aligned}
y_{m,t} &= Y_{m,t} - \langle Y_{\cdot,t}\rangle_{\text{group, training members}} \\
\text{state: } & y_{t+\ell}, \qquad \text{forward mean: } \bar y(t,h,L)=\tfrac{1}{L}\textstyle\sum_{k=0}^{L-1} y_{t+h+k}, \qquad \text{trend: } b(t,h,L),\; h\ge 1 \\
M_0 &: \hat y = f(L_t) \qquad M_1 : \hat y = f(L_t, X_{\le t}) \qquad M_2 : \hat y = f(L_t, X_{\le t}, Z_{t+1\ldots t+h+L-1}) \\
R^2_{\text{oos}} &= 1 - \frac{\sum (y-\hat y)^2}{\sum (y-\bar y_{\text{train}})^2}\ \text{on held-out members} \\
A &= R^2(M_1)-R^2(M_0), \qquad G = R^2(M_2)-R^2(M_1) \\
Z &= \hat Z(L_t, X_{\le t}) + \eta, \qquad P = R^2_{\text{oos}}(\hat Z, Z) \\
B &= R^2_{\text{oos}}\big(L_t \mid X_{t-5\ldots t-1}\big)
\end{aligned}
```

L is the local ice and ocean state at initialization. X is the state and history of a remote mode or circulation index. Z is its realized evolution over the target period. P is the predictability of the driver from the initial state. B measures how much of the local state is explained by preceding mode history, which is the test of H5.

Under a linear chain with no other pathway, the accessible part should approach P times the partial R² of the target on the realized driver. The study tests that relation. It is the chain rule for correlations, so it is a consistency check and not a finding in itself.

### E2. Specifying the retrospective model

The realized driver must enter M2 in the form the target can respond to. Our existing run used the decade mean of each index. A decadal trend responds to the trend of the driver inside the window, which a decade mean cannot see. The near-zero G in hand may therefore be a lower bound.

M2 is run in three forms and the largest cross-validated value is reported.

1. Mean and within-window linear trend of each index.
2. The full annual sequence over the target period, fitted by ridge regression.
3. Leading principal components of the realized field, for summer Z500 and SLP north of 60°N and for extra-Arctic SST.

Realized circulation partly responds to the ice. G for the atmosphere is a descriptive ceiling, not a causal share.

### E3. Predictor groups

| Group | Variables | Status in CESM2-LE |
| --- | --- | --- |
| Ice state | Extent, area, and their previous three years | In hand |
| Ice memory | Volume, thick-ice area, mean thickness over ice-covered area | Volume and thickness in hand. Thick-ice area to compute. |
| Ocean memory | Heat content to 100, 300 and 700 m by region, Arctic SST | 100 and 300 m in hand for 50 members. 700 m pending. |
| Remote ocean modes | Niño 3.4, IPO, PDO, AMV, subpolar North Atlantic SST | Niño 3.4 and IPO in hand. Others derived from SST. |
| Atmospheric circulation | AO, NAO, Arctic Dipole, summer Z500 and SLP principal components | To extract. Monthly SLP and Z500 only. |

### E4. Model hierarchy

1. Climatology of the anomaly, which is zero.
2. Persistence and an autoregressive model on extent history.
3. M0 with ice state, then with ice memory, then with ocean memory.
4. M1 for each remote group, added to the full M0.
5. M2 for each remote group in the three forms of E2.
6. Group ablation from the full model, refitted each time.

All fits are ordinary least squares for up to about five predictors and ridge beyond that. Neural networks are not needed. Our CNN matched a one-variable regression.

### E5. Validation and uncertainty

- Splits by member block, as now. As a check, split by the ocean initial state the members share.
- Forced response from training members only, within each forcing group. The current ensemble mean includes the test member.
- Standardization, principal components and ridge penalties fitted on training members only. Penalties chosen by nested cross-validation.
- Any filter one-sided, ending at year t.
- A member-block bootstrap interval on every R² and every increment.
- A permutation null for remote predictors. Shuffle them across members within each year.
- A smallest effect of interest, set in advance at an increment of 0.03.
- False discovery control across the region by season by lead grid.
- Skill reported by epoch or by mean-thickness bin, since memory changes with the mean state.
- Commonality partitions only for groups whose joint increment clears the 0.03 threshold. Negative commonalities are reported as such.

### E6. Positive controls

1. Global-mean temperature, already run. The ledger finds ocean memory there.
2. Winter Barents and Greenland Sea extent with heat content at 300 m. The literature says ocean memory exists there. If the ledger cannot recover it, the method is not trusted elsewhere.

A Pacific pacemaker ensemble in the CESM family, if one is available for CESM2, gives a dynamical benchmark for the statistical G. Availability needs checking.

### E7. Reading the outcomes

| Pattern | Reading |
| --- | --- |
| A near zero, G near zero | The driver does not matter for this predictand in this model |
| A near zero, G large, P near zero | The driver matters and is not foreseeable. H4. |
| A near zero, G large, P large | The statistical model fails to use available information. Check specification. |
| A positive, close to P times the partial R² on Z | Accessible skill is limited by driver predictability |
| A near zero, B large | Remote history is already stored in the local state. H5. |
| A or G larger regionally than pan-Arctic | Regional cancellation. H6. |
| A varies across models with teleconnection strength | Model representation. H7. |

## F. Minimum viable pilot in CESM2-LE

The pilot takes about six to eight weeks, uses scalar and principal-component inputs only, and ends in a written decision. No CMIP6 download happens before that decision.

### F1. Data

| Need | Source | Status |
| --- | --- | --- |
| September and March concentration on the model grid, 100 members | CESM2-LE `aice` | In hand |
| Thickness and volume | CESM2-LE `hi` | In hand |
| SST, Niño 3.4, IPO | CESM2-LE | In hand |
| Heat content to 100 and 300 m, 50 members | Cloud store extraction | In hand |
| Heat content to 700 m | Same extraction | Pending |
| Regional extent and area for the MASIE regions | Derived from `aice` | To compute |
| Thick-ice area and mean thickness over ice | Derived from `hi` and `aice` | To compute |
| PDO, AMV, subpolar North Atlantic SST | Derived from SST | To compute |
| Monthly SLP and Z500, 100 members | CESM2-LE `PSL`, `Z500` | To download. Small two-dimensional fields. |
| AO, NAO, Arctic Dipole, summer Z500 principal components | Derived | To compute |

AMOC is left out of the pilot. Subpolar North Atlantic heat content stands in for it.

### F2. Steps in order

1. Close open items, two days. Run the 700 m and decade-mean heat content ledgers. Confirm whether the Pacific increment vanishes with volume in the baseline. Add bootstrap intervals to the existing ledger.
2. Respecify the Pacific retrospective model, one week. Replace the decade mean with the within-window trend and the annual sequence. This shows whether the near-zero G holds.
3. Add realized circulation, one week. Run M2 with summer Z500 and SLP for the decadal trend and for September extent at leads 1 to 10.
4. Reproduce Wyburn-Powell and Jahn in CESM2-LE, two weeks. Use their regions, detrending, filter, indices, lags and correlation metric. Then change one element at a time. Add the regional ice state as a covariate. Score by out-of-sample R². Replace any centered filter with a one-sided one.
5. Regional and seasonal ledger, two weeks. Seven regions plus pan-Arctic, September and March, leads 1, 2, 3, 5 and 10. Include the winter Barents positive control.
6. Driver predictability, one week. Estimate P for each index from the initial state. Compare A with P times the partial R² on the realized driver. Compute B for volume against mode history.

### F3. Decision criteria

Expand to two or three more large ensembles if the winter Barents control is recovered and at least one of the following holds.

- Mode-only skill in step 4 falls by more than half once the ice state and one-sided information are imposed. Or it survives with an interval that excludes zero. Either result is a publishable reconciliation.
- Some region and season outside the winter Atlantic sector shows A of at least 0.03 with an interval that excludes zero.
- G for circulation is at least 0.2 and differs clearly between regions or seasons.

Redirect into the current manuscript if only circulation G is material, A is near zero everywhere outside the winter Atlantic, and step 4 shows no change. The result is then one section and one figure of the Machine Learning: Earth paper.

Abandon the linear ledger as a method if the winter Barents control is not recovered, or if the statistical G disagrees strongly with a pacemaker benchmark.

Choose the additional ensembles to span weak to strong Pacific coupling, using the eight ensembles of Wyburn-Powell and Jahn (2026). Check thickness and ocean output availability before committing.

## G. Manuscript structure and figures

The paper argues that what explains Arctic sea ice variability and what foretells it are different quantities, and it measures both by region, season and lead. A working title is "What explains Arctic sea ice variability is not what predicts it".

### G1. Narrative

1. Introduction. Drivers of variability and sources of predictability are studied in separate literatures. Mode-based multi-year skill and local-memory limits of one to three years have not been reconciled.
2. Data and methods. Large ensembles, predictands, three information sets, validation, positive controls.
3. The null case. September pan-Arctic ice. Local memory fades in two to three years, ocean modes add little at initialization or in hindsight, and realized circulation carries the remainder.
4. The reconciliation. Mode-only skill at 2 to 20 years, before and after conditioning on the ice state and one-sided information.
5. Where the ledger differs. Regions and seasons, with the winter Atlantic sector as the case where ocean memory gives accessible skill.
6. Why. Accessible skill against driver predictability times driver influence. Storage of remote history in volume.
7. Robustness across models, and what observations can and cannot arbitrate.
8. Discussion and conclusions.

### G2. Figures

1. Schematic of the three information sets on a time axis, with the initialization year, the target window and the realized driver. Pictures only, explanation in the caption.
2. Ledger for September pan-Arctic extent against lead. Stacked contributions of ice state, ice memory, ocean memory, accessible remote and retrospective remote, with intervals.
3. Mode-only skill against lag for each region in the Wyburn-Powell and Jahn setup, then with the ice-state covariate, then with one-sided filtering.
4. Maps or a region by season grid of A and G at leads of 1, 3, 5 and 10 years.
5. Scatter of A against P times the partial R² on the realized driver, one point per mode, region and season.
6. Storage. Fraction of volume at initialization explained by preceding mode history, and the shared versus unique partition.
7. Across models. A and G against each model's teleconnection strength.

If the pilot ends in the redirect branch, figures 1 and 2 go into the current manuscript and the rest are dropped.

## H. Annotated bibliography

Read levels. F means full text read, in most cases through a fetch tool that returns a digest. A means abstract or repository record only. M means metadata only.

### H1. Read first

| Reference | Why it matters | Read |
| --- | --- | --- |
| Wyburn-Powell, C., and A. Jahn (2024). Large-scale climate modes drive low-frequency regional Arctic sea ice variability. J. Climate 37, 4313 to 4333. [doi](https://doi.org/10.1175/JCLI-D-23-0326.1) | Novelty benchmark. Mode-only skill at 2 to 20 years with no local state. The claim objective 2 tests. | F |
| Wyburn-Powell, C., and A. Jahn (2026). Brief communication: The Interdecadal Pacific Oscillation is not a reliable indicator of the timing of an ice-free Arctic. The Cryosphere 20, 7013 to 7021. [doi](https://doi.org/10.5194/tc-20-7013-2026) | Model dependence of the IPO link across eight large ensembles. Guides model choice. | F |
| Blanchard-Wrigglesworth, E., and Q. Ding (2019). Tropical and midlatitude impact on seasonal polar predictability in the Community Earth System Model. J. Climate 32, 5997 to 6014. [doi](https://doi.org/10.1175/JCLI-D-19-0088.1) | Closest precedent for the retrospective experiment. Dynamical, 7-month lead, starts in one year only. Title as returned by search and to be confirmed. | F |
| Screen, J. A., and C. Deser (2019). Pacific Ocean variability influences the time of emergence of a seasonally ice-free Arctic Ocean. GRL 46, 2222 to 2231. [doi](https://doi.org/10.1029/2018GL081393) | IPO conditional on matched extent in CESM1. Reports initial IPO against later IPO trend. | F |
| Shmueli, G. (2010). To explain or to predict? Statistical Science 25, 289 to 310. [doi](https://doi.org/10.1214/10-STS330) | Foundation for the distinction. Explanatory here means causal theory testing. | A |
| McGraw, M. C., and E. A. Barnes (2018). Memory matters: A case for Granger causality in climate variability studies. J. Climate 31, 3289 to 3300. [doi](https://doi.org/10.1175/JCLI-D-17-0334.1) | Why a lagged regression without the target's own memory misleads. | F |
| Tietsche, S., E. Hawkins and J. J. Day (2016). Atmospheric and oceanic contributions to irreducible forecast uncertainty of Arctic surface climate. J. Climate 29, 331 to 346. [doi](https://doi.org/10.1175/JCLI-D-15-0421.1) | Atmosphere sets Arctic-wide irreducible uncertainty to about a year. Experiment design not confirmed. | A |
| Lenssen, N., L. Goddard and S. Mason (2020). Seasonal forecast skill of ENSO teleconnection maps. Weather and Forecasting 35. [doi](https://doi.org/10.1175/WAF-D-19-0235.1) | Known-driver upper bound against forecast-driver skill. Method precedent outside sea ice. | A |
| Li, Z., L. Zhang, Q. Gu, T. L. Delworth, X. Yang and others (2026). Skillful multiyear prediction of Atlantic sector Arctic sea ice and its link to AMOC variability. Commun. Earth Environ. 7, 961. [doi](https://doi.org/10.1038/s43247-026-03811-6) | Predictable-mode analysis applied to sea ice. Winter Atlantic only. | F |
| Patterson, M., I. Colfescu, N. Kirk and G. MacGilchrist (2026). Identifying Arctic states vulnerable to rapid ice loss with a convolutional neural network. [arXiv:2610.16584](https://arxiv.org/abs/2610.16584) | Recent competitor on local-state prediction of multi-year loss. No persistence baseline. | F |

### H2. Memory and initial-value predictability

| Reference | Why it matters | Read |
| --- | --- | --- |
| Blanchard-Wrigglesworth, E., C. M. Bitz and M. M. Holland (2011). Influence of initial conditions and climate forcing on predicting Arctic sea ice. GRL 38, L18503. [doi](https://doi.org/10.1029/2011GL048807) | Area 1 to 2 years, volume 3 to 4 years, forcing beyond 3. | F |
| Blanchard-Wrigglesworth, E., K. C. Armour, C. M. Bitz and E. DeWeaver (2011). Persistence and inherent predictability of Arctic sea ice in a GCM ensemble and observations. J. Climate 24, 231 to 250. [doi](https://doi.org/10.1175/2010JCLI3775.1) | Reemergence through thickness and SST. | A |
| Blanchard-Wrigglesworth, E., and M. Bushuk (2019). Robustness of Arctic sea-ice predictability in GCMs. Climate Dynamics 52, 5555 to 5566. [doi](https://doi.org/10.1007/s00382-018-4461-3) | Models are more persistent than observations. | F |
| Tietsche, S., and coauthors (2014). Seasonal to interannual Arctic sea ice predictability in current global climate models. GRL 41, 1035 to 1043. [doi](https://doi.org/10.1002/2013GL058755) | Limit near 3 years in four models. | A |
| Chevallier, M., and D. Salas-Mélia (2012). The role of sea ice thickness distribution in the Arctic sea ice potential predictability. J. Climate 25, 3025 to 3038. [doi](https://doi.org/10.1175/JCLI-D-11-00209.1) | Thick-ice area as predictor. | A |
| Day, J. J., E. Hawkins and S. Tietsche (2014). Will Arctic sea ice thickness initialization improve seasonal forecast skill? GRL 41, 7566 to 7575. [doi](https://doi.org/10.1002/2014GL061694) | Thickness matters for about 8 months. | F |
| Ordoñez, A. C., C. M. Bitz and E. Blanchard-Wrigglesworth (2018). Processes controlling Arctic and Antarctic sea ice predictability in the Community Earth System Model. J. Climate 31, 9771 to 9786. [doi](https://doi.org/10.1175/JCLI-D-18-0348.1) | Volume and thick-ice area beyond 2 months. | A |
| Holland, M. M., and coauthors (2019). Changing seasonal predictability of Arctic summer sea ice area in a warming climate. J. Climate 32, 4963 to 4979. [doi](https://doi.org/10.1175/JCLI-D-19-0034.1) | Thickness-based predictability is nonstationary. Title to be confirmed. | F |
| Guemas, V., and coauthors (2016). A review on Arctic sea-ice predictability and prediction on seasonal to decadal time-scales. QJRMS 142, 546 to 561. [doi](https://doi.org/10.1002/qj.2401) | Review. | A |
| Holland, M. M., and E. C. Hunke (2022). A review of Arctic sea ice climate predictability in large-scale Earth system models. Oceanography 35, 20 to 27. [doi](https://doi.org/10.5670/oceanog.2022.113) | Review. | F |
| Yeager, S. G., A. R. Karspeck and G. Danabasoglu (2015). Predicted slowdown in the rate of Atlantic sea ice loss. GRL 42, 10704 to 10713. [doi](https://doi.org/10.1002/2015GL065364) | Decadal skill for winter Atlantic ice. DOI and author list not confirmed in this session. | A |
| Årthun, M., and coauthors (2017). Skillful prediction of northern climate provided by the ocean. Nat. Commun. 8, 15875. [doi](https://doi.org/10.1038/ncomms15875) | Decade-scale lead for winter Atlantic extent. | F |
| Hoffman, L., F. Massonnet and A. Sticker (2025). Probabilistic forecasts of September Arctic sea ice extent at the interannual timescale with data-driven statistical models. JGR Machine Learning and Computation 2. [doi](https://doi.org/10.1029/2025JH000669) | Our M0 at leads of 1 to 10 years. | A |

### H3. Drivers and teleconnections

| Reference | Why it matters | Read |
| --- | --- | --- |
| Ding, Q., and coauthors (2017). Influence of high-latitude atmospheric circulation changes on summertime Arctic sea ice. Nat. Clim. Change 7, 289 to 295. [doi](https://doi.org/10.1038/nclimate3241) | Circulation as the main driver of September variability. | A |
| Ding, Q., A. Schweiger and I. Baxter (2022). Nudging observed winds in the Arctic to quantify associated sea ice loss from 1979 to 2020. J. Climate 35. [doi](https://doi.org/10.1175/JCLI-D-21-0893.1) | Realized winds imposed. Attribution fraction. | F |
| Roach, L. A., and E. Blanchard-Wrigglesworth (2022). Observed winds crucial for September Arctic sea ice loss. GRL 49. [doi](https://doi.org/10.1029/2022GL097884) | Same, independent group. | A |
| Gilbert, A., and coauthors (2025). Observed winds alone cannot explain recent Arctic warming and sea ice loss. Environ. Res.: Climate 4, 045009. [doi](https://doi.org/10.1088/2752-5295/ae11cb) | Three CESM2 members with 1850 forcing nudged to observed winds capture 12% of observed interannual variability. Not a perfect-model bound. | F |
| Baxter, I., and coauthors (2019). How tropical Pacific surface cooling contributed to accelerated sea ice melt from 2007 to 2012. J. Climate 32, 8583 to 8602. [doi](https://doi.org/10.1175/JCLI-D-18-0783.1) | Pacemaker. Model control has the opposite phase. | F |
| He, Z., A. Dai, B. Rose and M. Vuille (2024). J. Climate 37. [doi](https://doi.org/10.1175/JCLI-D-23-0520.1) | AMV and PMV pacemakers and Arctic ice. Title not recorded. | F |
| Bonan, D. B., and E. Blanchard-Wrigglesworth (2020). Nonstationary teleconnection between the Pacific Ocean and Arctic sea ice. GRL 47, e2019GL085666. [doi](https://doi.org/10.1029/2019GL085666) | Nonstationarity. | A |
| Topál, D., and coauthors (2020). An internal atmospheric process determining summertime Arctic sea ice melting in the next three decades. J. Climate 33, 7431 to 7454. [doi](https://doi.org/10.1175/JCLI-D-19-0803.1) | Few members reproduce the observed sign. | F |
| Topál, D., and Q. Ding (2023). Atmospheric circulation-constrained model sensitivity recalibrates Arctic climate projections. Nat. Clim. Change 13, 710 to 718. [doi](https://doi.org/10.1038/s41558-023-01698-1) | Models understate circulation sensitivity. | A |
| Zhang, R. (2015). Mechanisms for low-frequency variability of summer Arctic sea ice extent. PNAS 112, 4570 to 4575. [doi](https://doi.org/10.1073/pnas.1422296112) | Classic retrospective regression. | F |
| England, M. R., L. M. Polvani, J. Screen and A. C. Chan (2025). Minimal Arctic sea ice loss in the last 20 years, consistent with internal climate variability. GRL 52, e2025GL116175. [doi](https://doi.org/10.1029/2025GL116175) | The observed pause. | F |

### H4. Methods

| Reference | Why it matters | Read |
| --- | --- | --- |
| Granger, C. W. J. (1969). Investigating causal relations by econometric models and cross-spectral methods. Econometrica 37, 424 to 438. [doi](https://doi.org/10.2307/1912791) | Origin of conditional predictive causality. | M |
| Kretschmer, M., and coauthors (2021). Quantifying causal pathways of teleconnections. BAMS 102, E2247 to E2263. [doi](https://doi.org/10.1175/BAMS-D-20-0117.1) | Causal networks with expert knowledge. | A |
| DelSole, T., and M. K. Tippett (2018). Predictability in a changing climate. Climate Dynamics 51, 531 to 545. [doi](https://doi.org/10.1007/s00382-017-3939-8) | Forced against initial-value predictability. Often cited by its concept of generalized predictability, which is not its title. | A |
| Schneider, T., and S. M. Griffies (1999). A conceptual framework for predictability studies. J. Climate 12, 3133 to 3155. [doi](<https://doi.org/10.1175/1520-0442(1999)012%3C3133:ACFFPS%3E2.0.CO;2>) | Predictable component analysis. | A |
| Christensen, H. M., J. Berner and S. Yeager (2020). The value of initialization on decadal timescales. J. Climate 33, 7353 to 7370. [doi](https://doi.org/10.1175/JCLI-D-19-0571.1) | State-dependent predictability. | A |
| Vannitsem, S. (2023). Impact of tropical teleconnections on the long-range predictability of the atmosphere at midlatitudes. J. Phys. Complexity. [doi](https://doi.org/10.1088/2632-072X/ad04e8) | Perfect teleconnection predictability as a ceiling. | A |
| Zhao, T., and coauthors (2021). Hydrol. Earth Syst. Sci. 25, 5717. [doi](https://doi.org/10.5194/hess-25-5717-2021) | Overlap of R² to attribute forecast skill to ENSO. Title not recorded. | F |
| Pothapakula, P. K., C. Primo, S. Sørland and B. Ahrens (2020). Earth Syst. Dynam. 11, 903 to 923. [doi](https://doi.org/10.5194/esd-11-903-2020) | Partial information decomposition for two climate predictors. | A |
| Brennan, M. K., G. J. Hakim and E. Blanchard-Wrigglesworth (2023). Monthly Arctic sea-ice prediction with a linear inverse model. GRL 50. [doi](https://doi.org/10.1029/2022GL101656) | Which variables add skill in a linear dynamical model. | A |
| Labe, Z. M., and E. A. Barnes (2022). Predicting slowdowns in decadal climate warming trends with explainable neural networks. GRL 49, e2022GL098173. [doi](https://doi.org/10.1029/2022GL098173) | Trend target with onset-inclusive window. | F |
| Sévellec, F., and S. S. Drijfhout (2018). A novel probabilistic forecast system predicting anomalously warm 2018 to 2022 reinforcing the long-term global warming trend. Nat. Commun. 9, 3024. [doi](https://doi.org/10.1038/s41467-018-05442-8) | The system known as PROCAST. State targets with a persistence null. | A |
| Docquier, D., and coauthors (2022). GRL. [doi](https://doi.org/10.1029/2021GL095892) | Information flow to sea ice in a large ensemble. Only the AO tested. Title not recorded. | F |

### H5. Corrections to the starting bibliography

- All nineteen starting references exist. None had wrong findings attributed.
- DelSole and Tippett (2018) and Sévellec and Drijfhout (2018) are commonly cited by concept or system name, not by title.
- Guemas et al. is dated 2016 in print and 2014 online. Blanchard-Wrigglesworth and Bushuk is 2019 in print and 2018 online.
- Holland and Hunke (2022) does not itself state a limit of one to three years or name Atlantic heat transport as the decadal source. Cite the primary papers for those.
- The three-quarters local share in Blanchard-Wrigglesworth and Ding (2019) is the complement of a 25% gain, from starts in the year 2000 only. Cite it as indicative.

## I. Search documentation

The review followed the two-stage procedure of the vet-idea skill, a literature pass and then an independent adversarial pass, plus direct checks of the benchmark papers.

- Literature pass. About 65 web searches and 110 page fetches by a separate agent that saw only the framing and the claims. A further 25 searches and 8 fetches were run directly.
- Adversarial pass. A second agent saw the framing, the results in hand and the literature report. It rechecked three papers in full text. They were Blanchard-Wrigglesworth and Ding (2019), Gilbert et al. (2025) and Wyburn-Powell and Jahn (2024).
- Tools. General web search and page fetch. Open copies came from NSF PAR, NOAA and university repositories, Copernicus, PMC and arXiv.
- Internal sources. Repository notes and drafts in `slowdown_arctic_seaice`, read on 14 December 2026.

Search terms covered the following families.

- Wyburn-Powell and Jahn by title, follow-ups, thesis and citing work.
- Pacific and Atlantic teleconnections to Arctic sea ice, nonstationarity, pacemaker and wind-nudging experiments.
- Potential predictability, perfect-model experiments, thickness initialization, reemergence, decadal prediction systems, predictable modes and AMOC.
- Perfect prognosis, perfect predictor, known future driver, upper bound, perfect teleconnection.
- Predictable component analysis, average predictability time, low-frequency component analysis.
- Granger causality, causal networks, information flow, transfer entropy, partial information decomposition, commonality analysis, each with sea ice.
- Explanatory power against predictive skill, mathematical coupling, regression to the mean, trend against state predictability.
- Rapid ice loss events, the observed pause, neural network prediction of decadal sea ice.

## Limitations and unresolved items

The novelty verdict rests on not finding a counterexample, which is weaker than showing none exists.

- Full text was read through a fetch tool that returns a digest. No verbatim wording has been checked against a PDF. Two digests of Wyburn-Powell and Jahn (2024) disagreed on the member allocation in the multi-model set and on which of the four networks scored highest.
- The filter in Wyburn-Powell and Jahn (2024) is unresolved. The paper does not state its type or whether it is centered. Whether the CVDP IPO index is centered needs a check of the CVDP documentation and of their code repository, which could not be fetched. Objective 2 depends on this.
- No cited-by list for Wyburn-Powell and Jahn (2024) could be retrieved. Scholar, ADS and Crossref were unreachable. A forward citation search in Web of Science or Scopus is still needed.
- Two papers surfaced and could not be opened. One is a 2025 Climate Dynamics paper on Granger causality and Arctic sea ice (s00382-025-07623-w). The other is a 2026 npj Climate and Atmospheric Science paper (s41612-026-01438-0). Either could overlap.
- Not opened. Tietsche et al. (2016) full text, Lindsay et al. (2008), Koenigk et al. (2012), Gordon et al. (2021), DelSole and Tippett (2007, 2009), Hoffman et al. (2025) on the publisher page.
- No single figure for the IPO or PDO skill horizon was found. Published statements range from a few years to a decade.
- Some titles, page ranges and author lists in section H come from memory and are flagged there. The DOI for Yeager et al. (2015) was not confirmed.
- Results in hand are taken from repository notes dated to 16 September 2026. Later runs on the server are not reflected. Two numbers in the draft abstract are still marked pending in the text.
- The existing retrospective run used decade-mean indices. Until step 2 of the pilot is done, the statement that realized Pacific variability adds nothing is provisional.
- The availability of a CESM2 Pacific pacemaker ensemble, and of thickness and ocean output in other large ensembles, was not checked.
