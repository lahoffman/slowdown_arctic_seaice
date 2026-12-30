"""aies.py — main-text figures of the AIES manuscript that combine several experiments."""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
import xarray as xr

from . import maps
from . import style as st
from .style import plt

INDEX_NAMES = {"arctic": "Arctic SST", "nino34": "Niño 3.4", "ipo": "IPO", "amo": "AMO"}
LOGISTIC = {"logit_sie_anom": "SIE", "logit_arctic_sst": "Arctic SST", "logit_nino34": "Niño 3.4",
            "logit_ipo": "IPO", "logit_amo": "AMO", "logit_sie_ipo": "SIE and IPO"}


def _scaled(a, scale):
    return np.clip(a / (scale + 1e-12), -1, 1)


def fig_composite_before_after(before: Dict, after: Dict, labels=("window t to t+9", "window t+1 to t+10")):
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


def _strip(ax, rows, xlim):
    """Horizontal strip of per-split values with a median tick. rows = [(label, values, is_cnn)]."""
    for i, (_, v, is_cnn) in enumerate(rows):
        jitter = np.random.default_rng(i).uniform(-0.15, 0.15, v.size)
        ax.scatter(v, i + jitter, s=18, color=st.BLUE if is_cnn else st.MUTED, alpha=0.8, zorder=3)
        ax.plot([np.nanmedian(v)] * 2, [i - 0.3, i + 0.3], color=st.INK, lw=2, zorder=4)
        ax.text(xlim[1], i, f" {np.nanmedian(v):.2f}", va="center", ha="left", fontsize=11)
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


def fig_skill_before_after(base_dt0: xr.Dataset, cnn_dt1: Dict[str, xr.Dataset], metric: str = "AUROC", xlim=(0.4, 0.9)):
    """
    Test skill of the logistic regressions and the networks on the two trend windows.

    Args:
        base_dt0: baselines table of the network on the window t to t+9.
        cnn_dt1: {network label: baselines table} for the window t+1 to t+10; logistic rows come from the first.
    """
    left = _logistic_rows(base_dt0, metric) + [_cnn_row(base_dt0, "CNN, SST map", metric)]
    first = next(iter(cnn_dt1.values()))
    right = _logistic_rows(first, metric) + [_cnn_row(ds, lab, metric) for lab, ds in cnn_dt1.items()]
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.42 * max(len(left), len(right)) + 2.2), sharex=True)
    for ax, rows, title in ((axes[0], left, "(a) window t to t+9"), (axes[1], right, "(b) window t+1 to t+10")):
        _strip(ax, rows, xlim)
        ax.set_title(title, loc="left", weight="bold")
        ax.set_xlabel(f"{metric}, test members")
    fig.tight_layout()
    return fig


def fig_what_adds(resid: Dict[int, xr.Dataset], tails: Dict[str, Dict[int, xr.Dataset]], sets: Sequence[str] = ("arctic", "nino34", "ipo", "amo")):
    """
    (a) R² each index adds to SIE alone, for each trend length; (b, c) AUROC against trend length for
    slowdowns and rapid ice loss.

    Args:
        resid: {trend length: residual_skill dataset}.
        tails: {"slowdown" | "rapid loss": {trend length: baselines table}}.
    """
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
    ax = axes[0]
    lengths = sorted(resid, reverse=True)
    width = 0.8 / len(lengths)
    for i, w in enumerate(lengths):
        ds = resid[w]
        d = (ds["r2_sie_plus"].sel(timing="onset", set=list(sets)) - ds["r2_sie"]).values          # (set, split)
        xs = np.arange(len(sets)) + (i - (len(lengths) - 1) / 2) * width
        col = st.CATEGORICAL[i]
        for j in range(len(sets)):
            ax.scatter(np.full(d.shape[1], xs[j]), d[j], s=10, color=col, alpha=0.45, zorder=3)
        ax.bar(xs, np.nanmedian(d, axis=1), width=width * 0.9, color=col, alpha=0.75,
               label=f"{w} yr trend (SIE alone {float(ds['r2_sie'].median()):.3f})")
    ax.axhline(0, color=st.MUTED, lw=0.7)
    ax.set_xticks(range(len(sets)))
    ax.set_xticklabels([INDEX_NAMES.get(s, s) for s in sets])
    ax.set_ylabel("R² added to SIE alone, test members")
    ax.set_title("(a) what each index adds", loc="left", weight="bold")
    ax.legend(frameon=False, fontsize=10)
    st.tidy(ax)
    for ax, (tail, tables), lab in zip(axes[1:], tails.items(), "bc"):
        ws = sorted(tables)
        for i, (m, name) in enumerate(LOGISTIC.items()):
            if all(m in tables[w].model.values for w in ws):
                v = [float(np.nanmedian(tables[w]["metric_value"].sel(metric="AUROC", model=m).values)) for w in ws]
                ax.plot(ws, v, marker="o", lw=2.4 if m == "logit_sie_anom" else 1.4, color=st.INK if m == "logit_sie_anom" else st.CATEGORICAL[(i - 1) % len(st.CATEGORICAL)], label=name)
        ax.axhline(0.5, color=st.INK, ls=":", lw=1)
        ax.set_xticks(ws)
        ax.set_xlabel("trend length (years)")
        ax.set_ylim(0.48, 0.70)
        ax.set_title(f"({lab}) {tail}", loc="left", weight="bold")
        st.tidy(ax)
    axes[1].set_ylabel("AUROC, test members")
    axes[2].legend(frameon=False, fontsize=10, ncol=2)
    fig.tight_layout()
    return fig


def fig_observations(ds: xr.Dataset, predictor: str = "logit_sie_anom"):
    """
    The observed record. (a) probability of a slowdown from the logistic regression on SIE, with the
    share of networks voting yes as bars; (b) observed September SIE anomaly. Shading marks observed slowdowns.
    """
    years, p = ds["year"].values, ds[f"p_{predictor}"].values
    z = ds["obs_z"].values
    base = float(ds.attrs.get("base_rate", 0.17))
    fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, gridspec_kw=dict(height_ratios=[1.6, 1]))
    unknown = years[~np.isfinite(z)]
    for ax in axes:
        for y in years[np.isfinite(z) & (z > 1)]:
            ax.axvspan(y - 0.4, y + 0.4, color=st.C_EVENT, alpha=0.30, zorder=0)
        if unknown.size:
            ax.axvspan(unknown.min() - 0.5, unknown.max() + 0.5, color=st.GRID, alpha=0.45, zorder=0)
    ax = axes[0]
    if "cnn_vote_fraction" in ds:
        ax.bar(years, ds["cnn_vote_fraction"].values, width=0.7, color="#8b1a1a", alpha=0.5, zorder=2, label="share of networks voting slowdown")
    ax.fill_between(years, np.nanmin(p, 0), np.nanmax(p, 0), color=st.BLUE, alpha=0.2, lw=0)
    ax.plot(years, np.nanmedian(p, 0), color=st.BLUE, lw=2, zorder=3, label="logistic regression on SIE")
    ax.axhline(base, color=st.INK, ls="--", lw=0.8, label=f"base rate {base:.2f}")
    ax.set_ylim(0, 1.02)
    ax.set_ylabel("probability of a slowdown\nin t+1 to t+10")
    ax.legend(frameon=False, loc="upper right", fontsize=11)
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
    fig.tight_layout()
    return fig


def fig_slope_or_label(scores: Dict[str, Dict[str, np.ndarray]], xlim=(0.4, 0.8)):
    """
    AUROC for slowdowns and rapid ice loss from a network that predicts the label and one that predicts the slope.

    Args:
        scores: {"slowdown" | "rapid loss": {row label: AUROC values}}.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 3.4), sharex=True)
    for ax, (tail, rows), lab in zip(axes, scores.items(), "ab"):
        _strip(ax, [(k, np.asarray(v), k.startswith("CNN")) for k, v in rows.items()], xlim)
        ax.set_title(f"({lab}) {tail}", loc="left", weight="bold")
        ax.set_xlabel("AUROC, test members")
    fig.tight_layout()
    return fig
