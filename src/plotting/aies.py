"""aies.py — main-text figures of the AIES manuscript that combine several experiments."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import xarray as xr

from . import maps
from . import style as st
from .style import plt

INDEX_NAMES = {"arctic": "Arctic SST", "nino34": "Niño 3.4", "ipo": "IPO", "amo": "AMO"}
LOGISTIC = {"logit_sie_anom": "SIE", "logit_arctic_sst": "Arctic SST index", "logit_nino34": "Niño 3.4",
            "logit_ipo": "IPO", "logit_amo": "AMO", "logit_sie_ipo": "SIE and IPO"}


def _scaled(a, scale):
    return np.clip(a / (scale + 1e-12), -1, 1)


@st.larger_text(3)
def fig_composite_before_after(before: Dict, after: Dict, labels=("trend initialized from year t", "trend initialized from year t+1")):
    """
    Composite SST and relevance for correctly predicted slowdowns, for two networks.

    ``before`` and ``after`` come from CompositeAccumulator.result("TP", normalise=False). Both relevance
    maps share one colour scale, the 97th percentile of the first. Returns (fig, amplitude ratio).
    """
    scale = np.nanpercentile(np.abs(before["lrp"]), 97)
    ratio = float(np.nanpercentile(np.abs(after["lrp"]), 97) / scale)
    fig = plt.figure(figsize=(13, 8.6))
    for row, (comp, lab) in enumerate(((before, labels[0]), (after, labels[1]))):
        ax = maps.map_axes(fig, 2, 2, 2 * row + 1)
        maps.sst_panel(ax, comp["lon"], comp["lat"], _scaled(comp["sst"], np.nanpercentile(np.abs(comp["sst"]), 97)), f"({'ac'[row]}) SST, {lab}")
        ax = maps.map_axes(fig, 2, 2, 2 * row + 2)
        maps.lrp_panel(ax, comp["lon"], comp["lat"], _scaled(comp["lrp"], scale), f"({'bd'[row]}) relevance, {lab}")
    fig.subplots_adjust(hspace=0.3)
    return fig, ratio


@st.larger_text(3)
def fig_windows_and_composites(base_dt0: xr.Dataset, base_dt1: xr.Dataset, before: Dict, after: Dict,
                               labels=("trend initialized from year t", "trend initialized from year t+1")):
    """
    (a) Test AUROC of logistic regression on SIE and of the SST-map CNN on the two trend windows;
    (b to e) composite SST and relevance for correctly predicted slowdowns, for the CNN trained on each window.

    ``before`` and ``after`` come from CompositeAccumulator.result("TP", normalise=False). Both relevance
    maps share one colour scale, the 97th percentile of the first. Returns (fig, amplitude ratio).
    """
    scale = np.nanpercentile(np.abs(before["lrp"]), 97)
    ratio = float(np.nanpercentile(np.abs(after["lrp"]), 97) / scale)
    fig = plt.figure(figsize=(13.5, 12.5))
    gs = fig.add_gridspec(3, 2, height_ratios=[0.5, 1, 1], hspace=0.5, wspace=0.12)
    ax = fig.add_subplot(gs[0, :])
    rows = [("Logistic regression, September SIE", "logit_sie_anom"), ("CNN, JJA SST map", "cnn_median")]
    for i, (_, m) in enumerate(rows):
        v0, v1 = _auroc(base_dt0, m), _auroc(base_dt1, m)
        ax.plot([np.nanmedian(v0), np.nanmedian(v1)], [i, i], color=st.MUTED, lw=1.5, zorder=2)
        ax.scatter(v0, np.full(v0.size, i - 0.16), s=14, color=C0, alpha=0.4, zorder=3)
        ax.scatter(v1, np.full(v1.size, i + 0.16), s=14, color=C1, alpha=0.4, zorder=3)
        ax.scatter(np.nanmedian(v0), i, s=130, color=C0, edgecolor="k", linewidth=0.6, zorder=4, label=labels[0] if i == 0 else None)
        ax.scatter(np.nanmedian(v1), i, s=130, color=C1, edgecolor="k", linewidth=0.6, zorder=4, label=labels[1] if i == 0 else None)
    ax.axvline(0.5, color=st.INK, ls=":", lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_ylim(len(rows) - 0.5, -0.5)
    ax.set_xlabel("AUROC, test members")
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2)
    ax.set_title("(a)", loc="left", weight="bold")
    st.tidy(ax, "x")
    short = ("trend from year t", "trend from year t+1")
    for row, comp in enumerate((before, after)):
        mx = maps.map_axes(fig, gs[row + 1, 0])
        maps.sst_panel(mx, comp["lon"], comp["lat"], _scaled(comp["sst"], np.nanpercentile(np.abs(comp["sst"]), 97)), f"({'bd'[row]}) SST, {short[row]}")
        mx = maps.map_axes(fig, gs[row + 1, 1])
        maps.lrp_panel(mx, comp["lon"], comp["lat"], _scaled(comp["lrp"], scale), f"({'ce'[row]}) relevance, {short[row]}")
    return fig, ratio


def _strip(ax, rows, xlim):
    """Horizontal strip of per-split values with a median tick. rows = [(label, values, is_cnn)]."""
    for i, (_, v, is_cnn) in enumerate(rows):
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, v.size)
        ax.scatter(v, i + jitter, s=18, color=st.BLUE if is_cnn else st.MUTED, alpha=0.8, zorder=3)
        ax.plot([np.nanmedian(v)] * 2, [i - 0.3, i + 0.3], color=st.INK, lw=2, zorder=4)
        ax.text(xlim[1], i, f" {np.nanmedian(v):.2f}", va="center", ha="left", fontsize=plt.rcParams["font.size"] - 1)
    ax.axvline(0.5, color=st.INK, ls=":", lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.set_xlim(*xlim)
    ax.invert_yaxis()
    st.tidy(ax, "x")


def _logistic_rows(stacked, metric="AUROC"):
    have = set(stacked.model.values.tolist())
    return [(lab, stacked["metric_value"].sel(metric=metric, model=m).values, False) for m, lab in LOGISTIC.items() if m in have]


def _cnn_row(stacked, label, metric="AUROC"):
    return (label, stacked["metric_value"].sel(metric=metric, model="cnn_median").values, True)


LOGISTIC_PAIRS = {"logit_sie_arctic": "SIE and Arctic SST index", "logit_sie_nino34": "SIE and Niño 3.4", "logit_sie_ipo": "SIE and IPO",
                  "logit_sie_amo": "SIE and AMO"}
REGIONS = {"arctic": "Arctic\n(> 65°N)", "north_pacific": "North\nPacific", "tropical_pacific": "tropical\nPacific",
           "north_atlantic": "North\nAtlantic"}
C0, C1 = st.ORANGE, st.BLUE                       # window t to t+9, window t+1 to t+10


def _auroc(tab, model):
    return tab["metric_value"].sel(metric="AUROC", model=model).values


@st.larger_text(4)
def fig_models_two_windows(base_dt0: xr.Dataset, base_dt1: xr.Dataset, occlusion: Dict[str, xr.Dataset],
                           labels: Sequence[str] = ("trend window t to t+9", "trend window t+1 to t+10")):
    """
    (a) Test AUROC of the same models on the two trend windows; (b) change in the CNN's AUROC when one
    region of the SST map is set to zero, for the CNN trained on each window.

    Args:
        base_dt0, base_dt1: baselines tables whose cnn_median row is the SST-map CNN on that window.
        occlusion: {"window t to t+9": stack, "window t+1 to t+10": stack}, each with value(metric, region, split, run).
        labels: legend names of the two tables in (a), so the same figure can compare two trend lengths.
    """
    rows = [(f"Logistic regression, {lab}", m) for m, lab in LOGISTIC.items() if m != "logit_sie_ipo"] + [("CNN, JJA SST map", "cnn_median")]
    rows = [r for r in rows if r[1] in base_dt0.model.values and r[1] in base_dt1.model.values]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(16, 6.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    for i, (_, m) in enumerate(rows):
        v0, v1 = _auroc(base_dt0, m), _auroc(base_dt1, m)
        ax.plot([np.nanmedian(v0), np.nanmedian(v1)], [i, i], color=st.MUTED, lw=1.5, zorder=2)
        ax.scatter(v0, np.full(v0.size, i - 0.14), s=10, color=C0, alpha=0.35, zorder=3)
        ax.scatter(v1, np.full(v1.size, i + 0.14), s=10, color=C1, alpha=0.35, zorder=3)
        ax.scatter(np.nanmedian(v0), i, s=90, color=C0, edgecolor="k", linewidth=0.6, zorder=4, label=labels[0] if i == 0 else None)
        ax.scatter(np.nanmedian(v1), i, s=90, color=C1, edgecolor="k", linewidth=0.6, zorder=4, label=labels[1] if i == 0 else None)
    ax.axvline(0.5, color=st.INK, ls=":", lw=1)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("AUROC, test members")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.18), ncol=2)
    ax.set_title("(a)", loc="left", weight="bold")
    st.tidy(ax, "x")
    regions = list(REGIONS)
    width = 0.8 / len(occlusion)
    for i, ((lab, stack), c) in enumerate(zip(occlusion.items(), (C0, C1))):
        v = stack["value"].sel(metric="AUROC")
        d = (v.sel(region=regions) - v.sel(region="none")).stack(s=("split", "run")).values          # (region, n)
        xs = np.arange(len(regions)) + (i - (len(occlusion) - 1) / 2) * width
        bx.bar(xs, np.nanmedian(d, axis=1), width=width * 0.9, color=c, alpha=0.85, label=f"CNN trained on {lab}")
        for j in range(len(regions)):
            bx.scatter(xs[j] + np.random.default_rng(j).uniform(-0.3, 0.3, d.shape[1]) * width, d[j], s=6, color=c, alpha=0.35, zorder=3)
    bx.axhline(0, color=st.MUTED, lw=0.8)
    bx.set_xticks(range(len(regions)))
    bx.set_xticklabels([REGIONS[r] for r in regions])
    bx.set_ylabel("change in AUROC when the region\nof the SST map is set to zero")
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1)
    bx.set_title("(b)", loc="left", weight="bold")
    st.tidy(bx)
    fig.tight_layout()
    return fig


@st.larger_text(4)
def fig_inputs(base_dt1: xr.Dataset, occlusion: xr.Dataset = None):
    """
    Which inputs carry information about a slowdown in the ten-year trend that starts one year after the input year.
    (a) test AUROC of logistic regression for each input alone and for SIE with one SST index, and of the
        CNN with the JJA SST map (the cnn_median row of ``base_dt1``);
    (b) with ``occlusion``: change in the CNN's AUROC when one region of the SST map is set to zero.
    """
    single = {m: f"{lab}" for m, lab in LOGISTIC.items() if m != "logit_sie_ipo"}
    rows = [(lab, _auroc(base_dt1, m), False) for m, lab in {**single, **LOGISTIC_PAIRS}.items() if m in base_dt1.model.values]
    n_logistic = len(rows)
    if "cnn_median" in base_dt1.model.values:
        rows.append(("CNN, JJA SST map", _auroc(base_dt1, "cnn_median"), True))
    two = occlusion is not None
    fig, axes = plt.subplots(1, 2 if two else 1, figsize=(17 if two else 10, 7), gridspec_kw=dict(width_ratios=[1.2, 1]) if two else None)
    ax = axes[0] if two else axes
    _strip(ax, rows, (0.45, 0.8))
    ax.axvline(float(np.nanmedian(rows[0][1])), color=st.MUTED, lw=1, ls="--", zorder=1)
    for y in (len(single) - 0.5, n_logistic - 0.5):
        ax.axhline(y, color=st.GRID, lw=1)
    ax.set_xlabel("AUROC, test members")
    if two:
        ax.set_title("(a)", loc="left", weight="bold")
        names = {**REGIONS, "not_arctic": "outside\nthe Arctic"}
        v = occlusion["value"].sel(metric="AUROC")
        bx, regions = axes[1], [r for r in names if r in v["region"].values]
        d = (v.sel(region=regions) - v.sel(region="none")).stack(s=("split", "run")).values          # (region, n)
        bx.bar(range(len(regions)), np.nanmedian(d, axis=1), width=0.6, color=st.BLUE, alpha=0.85)
        for j in range(len(regions)):
            bx.scatter(j + np.random.default_rng(j).uniform(-0.2, 0.2, d.shape[1]), d[j], s=10, color=st.BLUE, alpha=0.35, zorder=3)
        bx.axhline(0, color=st.MUTED, lw=0.8)
        bx.set_xticks(range(len(regions)))
        bx.set_xticklabels([names[r] for r in regions])
        bx.set_ylabel("change in the CNN's AUROC when the region\nof the SST map is set to zero")
        bx.set_title("(b)", loc="left", weight="bold")
        st.tidy(bx)
    fig.tight_layout()
    return fig


@st.larger_text(4)
def fig_trend_regression(resid: Dict[int, xr.Dataset], sets: Sequence[str] = ("arctic", "nino34", "ipo", "amo")):
    """
    Linear regression of the trend itself (window starts one year after the input year), for each trend length.
    (a) R² from SIE alone; (b) variance explained by each SST index in the regression on SIE and that index
    (Hoffman, Mazloff et al. 2025: prediction with the coefficient of SIE set to zero). Files written before
    this measure was saved fall back to the R² added to SIE alone.
    """
    lengths = sorted(resid, reverse=True)
    colors = {w: st.CATEGORICAL[i] for i, w in enumerate(lengths)}
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(17, 6.5), gridspec_kw=dict(width_ratios=[1, 1.6]))
    for i, w in enumerate(lengths):
        v = np.asarray(resid[w]["r2_sie"].values).ravel()
        ax.bar(i, np.nanmedian(v), width=0.6, color=colors[w], alpha=0.75)
        ax.scatter(i + np.random.default_rng(i).uniform(-0.15, 0.15, v.size), v, s=22, color=colors[w], alpha=0.6, zorder=3)
    ax.axhline(0, color=st.MUTED, lw=0.7)
    ax.set_xticks(range(len(lengths)))
    ax.set_xticklabels([f"{w}-year\ntrend" for w in lengths])
    ax.set_ylabel("R² from SIE alone, test members")
    ax.set_title("(a)", loc="left", weight="bold")
    st.tidy(ax)
    width = 0.8 / len(lengths)
    for i, w in enumerate(lengths):
        ds = resid[w]
        new = "ve_index" in ds
        d = (ds["ve_index"].sel(timing="onset", set=list(sets)) if new
             else ds["r2_sie_plus"].sel(timing="onset", set=list(sets)) - ds["r2_sie"]).values      # (set, split)
        xs = np.arange(len(sets)) + (i - (len(lengths) - 1) / 2) * width
        for j in range(len(sets)):
            bx.scatter(np.full(d.shape[1], xs[j]), d[j], s=16, color=colors[w], alpha=0.5, zorder=3)
        bx.bar(xs, np.nanmedian(d, axis=1), width=width * 0.9, color=colors[w], alpha=0.75, label=f"{w}-year trend")
    bx.axhline(0, color=st.MUTED, lw=0.7)
    bx.set_xticks(range(len(sets)))
    bx.set_xticklabels([INDEX_NAMES.get(s, s) for s in sets])
    bx.set_ylabel("variance explained by the SST index in the\nregression with SIE, test members" if new else "R² added to SIE alone, test members")
    bx.set_title("(b)", loc="left", weight="bold")
    bx.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    st.tidy(bx)
    fig.tight_layout()
    return fig


def fig_tails(tails: Dict[str, Dict[int, xr.Dataset]]):
    """Test AUROC of logistic regression against trend length, for slowdowns and for rapid ice loss."""
    n = len(tails)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n + (1.5 if n == 1 else 0), 4.4), sharey=True, squeeze=False)
    axes = axes[0]
    for ax, (tail, tables), lab in zip(axes, tails.items(), "ab"):
        ws = sorted(tables)
        for i, (m, name) in enumerate(LOGISTIC.items()):
            if all(m in tables[w].model.values for w in ws):
                v = [float(np.nanmedian(_auroc(tables[w], m))) for w in ws]
                first = m == "logit_sie_anom"
                ax.plot(ws, v, marker="o", lw=2.4 if first else 1.4, color=st.INK if first else st.CATEGORICAL[(i - 1) % len(st.CATEGORICAL)], label=name)
        ax.axhline(0.5, color=st.INK, ls=":", lw=1)
        ax.set_xticks(ws)
        ax.set_xlabel("trend length (years)")
        if n > 1:
            ax.set_title(f"({lab}) {tail}", loc="left", weight="bold")
        st.tidy(ax)
    axes[0].set_ylabel("AUROC, test members")
    fig.legend(*axes[-1].get_legend_handles_labels(), frameon=False, fontsize=10, ncol=6 if n > 1 else 3, loc="lower center")
    fig.tight_layout(rect=(0, 0.07 if n > 1 else 0.14, 1, 1))
    return fig


def fig_cnn_variants(rows: Dict[str, np.ndarray], xlim=(0.45, 0.8)):
    """Test AUROC for slowdowns of each CNN configuration on the window t+1 to t+10, beside logistic regression on SIE."""
    fig, ax = plt.subplots(figsize=(9, 0.55 * len(rows) + 1.4))
    _strip(ax, [(k, np.asarray(v), k.startswith("CNN")) for k, v in rows.items()], xlim)
    ax.set_xlabel("AUROC, test members")
    fig.tight_layout()
    return fig


@st.larger_text(2)
def fig_observations(ds: xr.Dataset, predictor: str = "logit_sie_anom"):
    """
    The observed record. (a) fraction of the logistic regressions on SIE and of the CNNs that predict a slowdown,
    each model with its own training threshold; (b) observed September SIE anomaly. Shading marks observed slowdowns.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    years, z = ds["year"].values, ds["obs_z"].values
    logit = ds[f"vote_{predictor}"].values
    cnn = ds["cnn_vote_fraction_trained"].values if "cnn_vote_fraction_trained" in ds else None
    red = "#8b1a1a"
    fig, axes = plt.subplots(2, 1, figsize=(12, 7.4), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    unknown = years[~np.isfinite(z)]
    for ax in axes:
        for y in years[np.isfinite(z) & (z > 1)]:
            ax.axvspan(y - 0.45, y + 0.45, color=st.C_EVENT, alpha=0.30, zorder=0)
        if unknown.size:
            ax.axvspan(unknown.min() - 0.5, unknown.max() + 0.5, color=st.GRID, alpha=0.45, zorder=0)
    ax = axes[0]
    w = 0.38 if cnn is not None else 0.7
    ax.bar(years - (w / 2 if cnn is not None else 0), logit, width=w, color=st.BLUE, alpha=0.8, zorder=2)
    if cnn is not None:
        ax.bar(years + w / 2, cnn, width=w, color=red, alpha=0.6, zorder=2)
    ax.axhline(0.5, color=st.INK, ls="--", lw=0.8)
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("fraction of models\npredicting a slowdown")
    ax.set_title("(a)", loc="left", weight="bold")
    st.tidy(ax)
    ax = axes[1]
    sie = ds["sie_anom"].values
    ax.bar(years, sie, width=0.7, color=np.where(sie < 0, st.ORANGE, st.BLUE), alpha=0.8, zorder=2)
    ax.axhline(0, color=st.INK, lw=0.7)
    ax.set_ylabel("September SIE anomaly\n(million km²)")
    ax.set_xlabel("input year t")
    ax.set_title("(b)", loc="left", weight="bold")
    st.tidy(ax)
    handles = [Patch(color=st.BLUE, alpha=0.8, label="logistic regression, September SIE (9 models)"),
               Patch(color=red, alpha=0.6, label="CNN, JJA SST map (45 models)"),
               Line2D([], [], color=st.INK, ls="--", lw=0.8, label="half of the models"),
               Patch(color=st.C_EVENT, alpha=0.30, label="observed slowdown"),
               Patch(color=st.GRID, alpha=0.45, label="trend extends beyond the record")]
    if cnn is None:
        handles.pop(1)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    fig.legend(handles=handles, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.0))
    return fig


REGION_COLORS = {"arctic": "#0072B2", "north_pacific": "#009E73", "tropical_pacific": "#E69F00", "north_atlantic": "#CC79A7",
                 "nino4": "#D55E00", "nino34": "#882255", "nino3": "#56B4E9", "nino12": "#000000", "not_arctic": "#999999"}
REGION_NAMES = {"arctic": "Arctic", "north_pacific": "North Pacific", "tropical_pacific": "tropical Pacific", "north_atlantic": "North Atlantic",
                "nino4": "Niño 4", "nino34": "Niño 3.4", "nino3": "Niño 3", "nino12": "Niño 1+2", "not_arctic": "outside the Arctic"}


def _violins(ax, data: Dict[str, np.ndarray], order):
    """One violin per region in its colour, with the median as a white dot."""
    for i, r in enumerate(order):
        v = np.asarray(data[r], float); v = v[np.isfinite(v)]
        if v.size < 2:
            continue
        parts = ax.violinplot([v], positions=[i], widths=0.8, showextrema=False)
        for b in parts["bodies"]:
            b.set_facecolor(REGION_COLORS[r]); b.set_edgecolor(st.INK); b.set_alpha(0.85); b.set_linewidth(0.8)
        ax.scatter(i, np.median(v), s=45, color="w", edgecolor=st.INK, linewidth=1.0, zorder=4)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([REGION_NAMES[r].replace(" ", "\n", 1) for r in order], rotation=0)
    st.tidy(ax)


@st.larger_text(3)
def fig_xai_regions(lat, lon, lrp_map, boxes: Dict[str, Dict], relevance: Dict[str, np.ndarray], occlusion: Dict[str, np.ndarray]):
    """
    Where the XAI map puts relevance, and which regions the CNN depends on.
    (a) the regions; (b) composite LRP-z relevance for correctly predicted slowdowns (mean over the CNNs, on a scale of -1 to 1);
    (c) area-weighted mean absolute relevance in each region, in the units of the colour scale, one value per CNN;
    (d) change in AUROC when the region is set to zero, one value per CNN.

    Args:
        boxes: {region: {'lat': (a, b), 'lon': (c, d)}} with lon in 0 to 360.
        relevance, occlusion: {region: array over CNNs}. A region without a box (everything outside the Arctic) is drawn in (c) and (d) only.
    """
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(17, 12.5))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 1.05], hspace=0.42, wspace=0.16)
    kw = dict(transform=maps.ccrs.PlateCarree()) if maps.HAS_CARTOPY else {}
    ax = maps.map_axes(fig, gs[0, 0])
    maps.global_map(ax, lon, lat, np.full((len(lat), len(lon)), np.nan), "Greys", 0, 1, cbar=False)
    for r, b in boxes.items():
        (la0, la1), (lo0, lo1) = b["lat"], b["lon"]
        lo0, lo1 = max(lo0, 0.5), min(lo1, 359.5)
        big = not r.startswith("nino")
        ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, facecolor=REGION_COLORS[r] if big else "none", alpha=0.45 if big else 1.0,
                               edgecolor=REGION_COLORS[r], lw=1.5 if big else 2.4, zorder=3 if big else 5, label=REGION_NAMES[r], **kw))
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.04), handlelength=1.2, columnspacing=1.0)
    ax.set_title("(a)", loc="left", weight="bold")
    bx = maps.map_axes(fig, gs[0, 1])
    im = maps.global_map(bx, lon, lat, lrp_map, st.CMAP_LRP_SIGNED, -1, 1, cbar=False)
    for r, b in boxes.items():
        (la0, la1), (lo0, lo1) = b["lat"], b["lon"]
        lo0, lo1 = max(lo0, 0.5), min(lo1, 359.5)
        bx.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, edgecolor=REGION_COLORS[r], lw=1.4, zorder=5, **kw))
    fig.colorbar(im, ax=bx, orientation="horizontal", fraction=0.05, pad=0.06, shrink=0.7, label="relevance (scaled to the 99th percentile)")
    bx.set_title("(b)", loc="left", weight="bold")
    order = [r for r in REGION_COLORS if r in relevance]
    cx = fig.add_subplot(gs[1, 0]); _violins(cx, relevance, order)
    cx.set_ylabel("area-weighted mean absolute relevance\n(units of the color scale)"); cx.set_ylim(0, None)
    cx.set_title("(c)", loc="left", weight="bold")
    order = [r for r in REGION_COLORS if r in occlusion]
    dx = fig.add_subplot(gs[1, 1]); _violins(dx, occlusion, order)
    dx.axhline(0, color=st.INK, lw=0.8, ls="--", zorder=1)
    dx.set_ylabel("change in AUROC when the\nregion is set to zero")
    dx.set_title("(d)", loc="left", weight="bold")
    for a2 in (cx, dx):
        a2.set_xticklabels([REGION_NAMES[r] for r in REGION_COLORS if r in (relevance if a2 is cx else occlusion)],
                           rotation=40, ha="right", rotation_mode="anchor")
        plt.setp(a2.get_xticklabels(), fontsize=plt.rcParams["xtick.labelsize"] - 2)
    return fig


@st.larger_text(3)
def fig_relevance_two_groups(lat, lon, slowdown_map, other_map, boxes: Dict[str, Dict] = None):
    """
    LRP-z relevance for (a) correctly predicted slowdowns and (b) correctly predicted non-slowdowns.
    Each map is the mean over the CNNs, on a scale of -1 to 1 (divided by its own 99th percentile).
    """
    from matplotlib.patches import Rectangle
    fig = plt.figure(figsize=(17, 6.6))
    gs = fig.add_gridspec(1, 2, wspace=0.08)
    kw = dict(transform=maps.ccrs.PlateCarree()) if maps.HAS_CARTOPY else {}
    axes = []
    for j, (m, letter) in enumerate(((slowdown_map, "(a)"), (other_map, "(b)"))):
        ax = maps.map_axes(fig, gs[0, j]); axes.append(ax)
        im = maps.global_map(ax, lon, lat, m, st.CMAP_LRP_SIGNED, -1, 1, cbar=False)
        for r, b in (boxes or {}).items():
            (la0, la1), (lo0, lo1) = b["lat"], b["lon"]
            lo0, lo1 = max(lo0, 0.5), min(lo1, 359.5)
            ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, edgecolor=REGION_COLORS[r], lw=1.4, zorder=5, **kw))
        ax.set_title(letter, loc="left", weight="bold")
    fig.colorbar(im, ax=axes, orientation="horizontal", fraction=0.05, pad=0.08, shrink=0.45, label="relevance (scaled to the 99th percentile)")
    return fig


@st.larger_text(3)
def fig_xai_regions_wide(lat, lon, lrp_map, boxes: Dict[str, Dict], relevance: Dict[str, np.ndarray], occlusion: Dict[str, np.ndarray]):
    """
    Main Fig 4. (a) composite LRP-z relevance for correctly predicted slowdowns with the regions outlined, across the top row;
    (b) area-weighted mean absolute relevance in each region, one value per CNN; (c) change in AUROC when the region is set to zero.
    Only the regions in ``boxes`` and 'not_arctic' are drawn. ``fig_xai_regions`` is the earlier four-panel version with the Niño regions.
    """
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle
    keep = [r for r in REGION_COLORS if r in boxes or r == "not_arctic"]
    fig = plt.figure(figsize=(17, 15))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1], hspace=0.3, wspace=0.28)
    kw = dict(transform=maps.ccrs.PlateCarree()) if maps.HAS_CARTOPY else {}
    ax = maps.map_axes(fig, gs[0, :])
    im = maps.global_map(ax, lon, lat, lrp_map, st.CMAP_LRP_SIGNED, -1, 1, cbar=False)
    for r, b in boxes.items():
        (la0, la1), (lo0, lo1) = b["lat"], b["lon"]
        lo0, lo1 = max(lo0, 0.5), min(lo1, 359.5)
        ax.add_patch(Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, edgecolor=REGION_COLORS[r], lw=2.6, zorder=5, **kw))
    ax.legend(handles=[Line2D([], [], color=REGION_COLORS[r], lw=3, label=REGION_NAMES[r]) for r in boxes], frameon=False, ncol=len(boxes),
              loc="upper center", bbox_to_anchor=(0.5, -0.03), handlelength=1.4, columnspacing=1.4)
    fig.colorbar(im, ax=ax, orientation="vertical", fraction=0.025, pad=0.02, shrink=0.8, label="relevance (scaled to the 99th percentile)")
    ax.set_title("(a)", loc="left", weight="bold")
    for j, (data, ylab, letter) in enumerate(((relevance, "area-weighted mean absolute relevance\n(units of the color scale)", "(b)"),
                                              (occlusion, "change in AUROC when the\nregion is set to zero", "(c)"))):
        order = [r for r in keep if r in data]
        a2 = fig.add_subplot(gs[1, j]); _violins(a2, data, order)
        a2.set_xticklabels([REGION_NAMES[r] for r in order], rotation=30, ha="right", rotation_mode="anchor")
        a2.set_ylabel(ylab); a2.set_title(letter, loc="left", weight="bold")
        if j == 0:
            a2.set_ylim(0, None)
        else:
            a2.axhline(0, color=st.INK, lw=0.8, ls="--", zorder=1)
    return fig


@st.larger_text(2)
def fig_composites_two_groups(slow: Dict, other: Dict):
    """
    Composite SST input (top row) and LRP-z relevance (bottom row) for correctly predicted slowdowns (left) and
    correctly predicted non-slowdowns (right). ``slow`` and ``other`` come from CompositeAccumulator.result(..., normalise=False).
    Each map is divided by the 97th percentile of its own absolute value. Returns (fig, dict of amplitudes and pattern correlations).
    """
    names = ("slowdowns", "non-slowdowns")                       # correctly predicted ones; the caption says so
    p97 = lambda a: float(np.nanpercentile(np.abs(a), 97))
    fig = plt.figure(figsize=(13, 8.6))
    for col, (comp, lab) in enumerate(((slow, names[0]), (other, names[1]))):
        ax = maps.map_axes(fig, 2, 2, col + 1)
        maps.sst_panel(ax, comp["lon"], comp["lat"], _scaled(comp["sst"], p97(comp["sst"])), f"({'ab'[col]}) SST, {lab}")
        ax = maps.map_axes(fig, 2, 2, col + 3)
        maps.lrp_panel(ax, comp["lon"], comp["lat"], _scaled(comp["lrp"], p97(comp["lrp"])), f"({'cd'[col]}) relevance, {lab}")
    fig.subplots_adjust(hspace=0.3)

    def corr(a, b):
        k = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[k], b[k])[0, 1])
    stats = {"sst amplitude, non-slowdowns as a share of slowdowns": p97(other["sst"]) / p97(slow["sst"]),
             "relevance amplitude, non-slowdowns as a share of slowdowns": p97(other["lrp"]) / p97(slow["lrp"]),
             "pattern correlation of the two SST composites": corr(slow["sst"], other["sst"]),
             "pattern correlation of the two relevance composites": corr(slow["lrp"], other["lrp"]),
             "pattern correlation of the absolute values of the two relevance composites": corr(np.abs(slow["lrp"]), np.abs(other["lrp"]))}
    return fig, stats
