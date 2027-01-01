"""
figures_aies.py — the figures the AIES manuscript uses, under their manuscript names, and nothing else.

One entry per file in manuscript_aies/figures/ (see manuscript_aies/figure_audit.md for what each shows). Kinds:
  make_figure : scripts/make_figure.py with ``ids`` and ``args``; fig_<id><suffix>.pdf is renamed to the key.
  diagnostic  : copy results/figures/diagnostics/<src> to the key. The aies_* sources come from
                scripts/13_paper_figures.py, so run that first.
Fig_2.png is not here: it is drawn on the laptop by scripts/15_fig2_two_panels.py, which needs the CMIP table.
The --tag values are folder names on profx: rel_base = SST-map CNN on the window t to t+9, off1 = the same
on t+1 to t+10, off1_aux = with SIE as a second input, off1_pacific = map south of 50N with SIE.
The earlier 44-figure list is in configs/figures_aies_all.py.
"""

OFF1 = ["--trend-offset", "1"]                    # window t+1 to t+10
NET = ["--tag", "off1"]                           # SST-map CNN on the window t+1 to t+10

MAIN = {
    "Fig_1.pdf": dict(kind="make_figure", ids=["1"], args=OFF1, needs="labels"),
    "Fig_3.png": dict(kind="diagnostic", src="aies_inputs.png", needs="13_paper_figures.py inputs"),
    "Fig_4.png": dict(kind="diagnostic", src="aies_xai_regions.png", needs="13_paper_figures.py xai_regions (after 05b_xai_compare.py and 08_occlusion.py for off1 and the Niño boxes)"),
    "Fig_5.png": dict(kind="diagnostic", src="aies_observations_oisst.png", needs="13_paper_figures.py observations"),
}

# The four methods for non-slowdowns (S10) and the slowdown and non-slowdown composites (S11) come straight after S9; the rest moved up by two.
# Renumbered on 1 January: the two-window figure and the composites (old main Fig 3, maps only) now come before the four XAI methods.
SUPPLEMENT = {
    "Fig_S1.pdf": dict(kind="make_figure", ids=["S1"], args=OFF1, needs="labels"),
    "Fig_S2.pdf": dict(kind="make_figure", ids=["S2"], args=OFF1, needs="labels"),
    "Fig_S3.pdf": dict(kind="make_figure", ids=["S3"], args=[], needs="02_cesm2le_forced"),
    "Fig_S4.pdf": dict(kind="make_figure", ids=["S4"], args=OFF1, needs="labels"),
    "Fig_S5.pdf": dict(kind="make_figure", ids=["S8"], args=NET + OFF1, needs="metrics of the SST-map CNN"),
    "Fig_S6.pdf": dict(kind="make_figure", ids=["learning_curves"], args=NET, needs="training histories of the SST-map CNN"),
    "Fig_S7.png": dict(kind="diagnostic", src="aies_models_two_windows.png", needs="13_paper_figures.py two_windows"),
    "Fig_S8.png": dict(kind="diagnostic", src="aies_composites_two_windows.png", needs="13_paper_figures.py composites"),
    "Fig_S9.png": dict(kind="diagnostic", src="xai_compare_all_cnns_off1.png", needs="05b_xai_compare.py --tag off1 for all splits and runs, then 17_attribution_all_cnns.py --tag off1"),
    "Fig_S10.png": dict(kind="diagnostic", src="xai_compare_all_cnns_off1_true_negatives.png", needs="17_attribution_all_cnns.py --tag off1 (after 05b_xai_compare.py saved the non-slowdown maps for all 45 CNNs)"),
    "Fig_S11.png": dict(kind="diagnostic", src="aies_composites_two_groups.png", needs="13_paper_figures.py composites_two_groups"),
    "Fig_S12.png": dict(kind="diagnostic", src="aies_cnn_variants.png", needs="13_paper_figures.py cnn_variants"),
    "Fig_S13.png": dict(kind="diagnostic", src="aies_trend_regression.png", needs="13_paper_figures.py trend_regression"),
    "Fig_S14.png": dict(kind="diagnostic", src="aies_tails.png", needs="13_paper_figures.py tails"),
    "Fig_S15.pdf": dict(kind="make_figure", ids=["S18"], args=[], needs="02_obs_compare_products"),
    "Fig_S16.pdf": dict(kind="make_figure", ids=["S19"], args=[], needs="09_obs_forced_removal"),
    "Fig_S17.png": dict(kind="diagnostic", src="aies_observations_ersst.png", needs="13_paper_figures.py observations_ersst"),
}

MANIFEST = {**SUPPLEMENT, **MAIN}
