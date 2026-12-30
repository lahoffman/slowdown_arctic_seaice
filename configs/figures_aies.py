"""
figures_aies.py — the figures the AIES manuscript uses, and nothing else.

One entry per file in manuscript_aies/figures/. Two kinds:
  make_figure : scripts/make_figure.py with ``ids`` and ``args``; fig_<id><suffix>.pdf is renamed to the key.
  diagnostic  : copy results/figures/diagnostics/<src> to the key. The aies_* sources come from
                scripts/13_paper_figures.py, so run that first.
Experiment numbers are those of 30 December (docs/PAPER_PLAN_2DAY.md). The --tag values are the folder
names on profx: rel_base = experiment 3, off1 = 7, off1_aux = 8, off1_pacific = 9.
The earlier 44-figure list is in configs/figures_aies_all.py.
"""

OFF1 = ["--trend-offset", "1"]                    # window t+1 to t+10
NET7 = ["--tag", "off1"]                          # the simplest network on the corrected window
OCCLUSION = ["--occlusion-tags", "rel_base", "off1", "off1_aux", "off1_pacific"]

MAIN = {
    "fig_1.pdf":         dict(kind="make_figure", ids=["1"], args=OFF1, needs="labels"),
    # fig_2.png is drawn on the laptop by scripts/15_fig2_two_panels.py (it needs the CMIP table); this is its first panel alone
    "gmt_coupling_check.png": dict(kind="diagnostic", src="gmt_coupling_check.png", needs="experiment 1 (09_gmt_coupling_check.py)"),
    "fig_3.png":         dict(kind="diagnostic", src="aies_fig3_composites.png", needs="13_paper_figures.py fig3 (experiments 3 and 7)"),
    "fig_occlusion.pdf": dict(kind="make_figure", ids=["occlusion"], args=OCCLUSION, needs="08_occlusion (experiments 3, 7, 8, 9)"),
    "fig_4.png":         dict(kind="diagnostic", src="aies_fig4_skill.png", needs="13_paper_figures.py fig4 (experiments 2, 3, 5, 7, 8, 9)"),
    "fig_5.png":         dict(kind="diagnostic", src="aies_fig5_what_adds.png", needs="13_paper_figures.py fig5 (experiments 5 and 6)"),
    "fig_6.png":         dict(kind="diagnostic", src="aies_fig6_observations.png", needs="13_paper_figures.py fig6 (experiment 11)"),
}

SUPPLEMENT = {
    "fig_S1.pdf":  dict(kind="make_figure", ids=["S1"], args=OFF1, needs="labels"),
    "fig_S2.pdf":  dict(kind="make_figure", ids=["S2"], args=OFF1, needs="labels"),
    "fig_S3.pdf":  dict(kind="make_figure", ids=["S3"], args=[], needs="02_cesm2le_forced"),
    "fig_S4.pdf":  dict(kind="make_figure", ids=["S4"], args=OFF1, needs="labels"),
    "xai_compare_cnn_sstmap_slowdown_dt0.png": dict(kind="diagnostic", src="xai_compare_rel_base.png", needs="experiment 4 (05b_xai_compare.py --tag rel_base)"),
    "fig_S6.pdf":  dict(kind="make_figure", ids=["S6"], args=NET7 + OFF1, needs="experiment 7 predictions"),
    "fig_S7.pdf":  dict(kind="make_figure", ids=["S7"], args=NET7 + OFF1, needs="experiment 7 predictions"),
    "fig_S8.pdf":  dict(kind="make_figure", ids=["S8"], args=NET7 + OFF1, needs="experiment 7 metrics"),
    "fig_S9.pdf":  dict(kind="make_figure", ids=["S9"], args=NET7 + OFF1, needs="experiment 7 predictions"),
    "fig_S10.pdf": dict(kind="make_figure", ids=["S10"], args=NET7 + OFF1, needs="experiment 7 predictions"),
    "fig_learning_curves.pdf": dict(kind="make_figure", ids=["learning_curves"], args=NET7, needs="experiment 7 training histories"),
    "event_stats_cnn_sstmap-sie_slowdown_dt1.png": dict(kind="diagnostic", src="event_stats_off1_aux.png", needs="09_event_stats --tag off1_aux"),
    "slope_or_label.png": dict(kind="diagnostic", src="aies_slope_or_label.png", needs="13_paper_figures.py slope (experiments 8 and 10)"),
    "regression_cnn_sstmap-sie_trend_dt1.png": dict(kind="diagnostic", src="regression_off1_aux.png", needs="experiment 10 (04_cesm2le_cnn_regress.py)"),
    "obs_predict_ersst.png": dict(kind="diagnostic", src="obs_predict_w10_off1_ersst_linear.png", needs="experiment 11 with ERSST"),
    "fig_S18.pdf": dict(kind="make_figure", ids=["S18"], args=[], needs="02_obs_compare_products"),
    "fig_S19.pdf": dict(kind="make_figure", ids=["S19"], args=[], needs="09_obs_forced_removal"),
}

MANIFEST = {**SUPPLEMENT, **MAIN}
