"""xai_compare.py — composites from several attribution methods beside the occlusion result."""

from __future__ import annotations

import numpy as np

from . import maps
from . import style as st
from .style import plt

LABELS = {"lrp_z": "LRP-z", "lrp_epsilon": "LRP-ε", "lrp_a2b1": "LRP-α2β1", "deep_taylor": "DeepTaylor",
          "integrated_gradients": "Integrated gradients", "smoothgrad": "SmoothGrad",
          "input_x_gradient": "Input × gradient", "gradient": "Gradient", "shap_deep": "SHAP (Deep)"}
REG = {"arctic": "Arctic", "north_pacific": "N. Pacific", "tropical_pacific": "trop. Pacific", "north_atlantic": "N. Atlantic",
       "nino12": "Niño 1+2", "nino3": "Niño 3", "nino34": "Niño 3.4", "nino4": "Niño 4"}


@st.larger_text(4)
def plot_xai_compare(comps: dict, row: dict, area: dict, lat, lon, out_png):
    """Top: TP-composite relevance per method (normalised). Bottom: region share of |relevance| per method vs area share and occlusion ΔAUROC."""
    ms = list(comps); n = len(ms); ncol = 2 if n == 4 else min(4, n); nrow = int(np.ceil(n / ncol))        # four methods: a 2 by 2 square of maps
    fig = plt.figure(figsize=(max(7.0 * ncol, 14), 4.0 * nrow + 6.0))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1] * nrow + [1.5])
    for i, m in enumerate(ms):
        ax = maps.map_axes(fig, gs[i // ncol, i % ncol])
        maps.global_map(ax, lon, lat, comps[m]["tp"], st.CMAP_LRP_SIGNED, -1, 1, cbar=False)
        ax.set_title(f"({'abcdefghij'[i]}) {LABELS.get(m, m)}", loc="left", weight="bold")
    ax = fig.add_subplot(gs[nrow, :])
    regs = list(area); x = np.arange(len(regs)); w = 0.8 / (n + 1)
    for i, m in enumerate(ms):
        ax.bar(x + (i - n / 2) * w, [row["share"][m][r] for r in regs], width=w * 0.95,
               color=st.CATEGORICAL[i % len(st.CATEGORICAL)], label=LABELS.get(m, m))
    ax.scatter(x, [area[r] for r in regs], marker="_", s=600, color=st.INK, zorder=4, label="share of ocean area")
    ax.set_xticks(x); ax.set_xticklabels([REG.get(r, r) for r in regs]); ax.set_ylabel("share of absolute relevance")
    if row.get("occ"):
        ax2 = ax.twinx()
        ax2.scatter(x, [row["occ"].get(r, np.nan) for r in regs], marker="D", s=70, color=st.C_EVENT, zorder=5,
                    label="change in AUROC, region set to zero")
        ax2.axhline(0, color=st.MUTED, lw=0.7); ax2.set_ylabel("change in AUROC when the\nregion is set to zero", color=st.C_EVENT)
        h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    else:
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_title(f"({'abcdefghij'[n]})", loc="left", weight="bold")
    st.tidy(ax)
    fig.tight_layout()
    if out_png is None:
        return fig
    st.save(fig, out_png)


def _region_outlines(ax, boxes: dict):
    """Thin black outline of each region; a region that spans every longitude is drawn as its southern edge."""
    kw = dict(transform=maps.ccrs.PlateCarree()) if maps.HAS_CARTOPY else {}
    for b in boxes.values():
        (la0, la1), (lo0, lo1) = b["lat"], b["lon"]
        if lo1 - lo0 >= 360:
            ax.plot([0.5, 359.5], [la0, la0], color=st.INK, lw=1.2, zorder=5, **kw)
        else:
            ax.add_patch(maps.Rectangle((lo0, la0), lo1 - lo0, la1 - la0, fill=False, lw=1.2, edgecolor=st.INK, zorder=5, **kw))


@st.larger_text(4)
def plot_xai_compare_all(mean_maps: dict, n_used: dict, rel: dict, occ, regs, boxes: dict, lat, lon, out_png, n_total: int,
                         ylabel="absolute relevance per ocean grid cell\n(1 = mean of all ocean grid cells)", ref_label="mean over all ocean grid cells"):
    """Same layout as plot_xai_compare, for every CNN together.

    Args:
        mean_maps: {method: mean over CNNs of each CNN's normalised composite (lat, lon)}.
        n_used: {method: number of CNNs that gave a map}.
        rel: {method: array (CNN, region)}, mean absolute relevance per ocean grid cell in the region divided by
            the mean over all ocean grid cells (1 = same as the ocean as a whole); NaN where the method gave nothing.
        occ: array (CNN, region), change in AUROC when the region is set to zero.
        regs: region names in the order of the columns; boxes: {region: {'lat', 'lon'}}, outlined on the last map.
    """
    ms = list(mean_maps); n = len(ms); ncol = 2 if n == 4 else min(4, n); nrow = int(np.ceil(n / ncol))
    fig = plt.figure(figsize=(max(7.0 * ncol, 14), 4.0 * nrow + 6.0))
    gs = fig.add_gridspec(nrow + 1, ncol, height_ratios=[1] * nrow + [1.5])
    for i, m in enumerate(ms):
        ax = maps.map_axes(fig, gs[i // ncol, i % ncol])
        f = mean_maps[m]; s = np.nanpercentile(np.abs(f[np.isfinite(f) & (f != 0)]), 99)
        maps.global_map(ax, lon, lat, np.clip(f / s, -1, 1), st.CMAP_LRP_SIGNED, -1, 1, cbar=False)
        if i == n - 1:
            _region_outlines(ax, boxes)
        ax.set_title(f"({'abcdefghij'[i]}) {LABELS.get(m, m)}, {n_used[m]} of {n_total} CNNs", loc="left", weight="bold")
    ax = fig.add_subplot(gs[nrow, :])
    x = np.arange(len(regs)); w = 0.8 / (n + 1)                      # n bars and the occlusion marker share one group, centred on the tick
    for i, m in enumerate(ms):
        v = rel[m]; xs = x + (i - n / 2) * w
        ax.bar(xs, np.nanmedian(v, axis=0), width=w * 0.95, color=st.CATEGORICAL[i % len(st.CATEGORICAL)], label=LABELS.get(m, m))
        ax.vlines(xs, np.nanmin(v, axis=0), np.nanmax(v, axis=0), color=st.INK, lw=1.0, zorder=3)
    ax.axhline(1, color=st.INK, lw=1.5, ls="--", zorder=4, label=ref_label)
    for xv in x[:-1] + 0.5:
        ax.axvline(xv, color=st.GRID, lw=1.0, zorder=0)
    ax.set_xlim(-0.5, len(regs) - 0.5)
    ax.set_xticks(x); ax.set_xticklabels([REG.get(r, r) for r in regs])
    ax.set_ylabel(ylabel)
    ax2 = ax.twinx(); xo = x + (n / 2) * w
    ax2.vlines(xo, np.nanmin(occ, axis=0), np.nanmax(occ, axis=0), color=st.C_EVENT, lw=1.5, zorder=4)
    ax2.scatter(xo, np.nanmedian(occ, axis=0), marker="D", s=70, color=st.C_EVENT, zorder=5, label="change in AUROC, region set to zero")
    ax2.axhline(0, color=st.C_EVENT, lw=0.7, ls=":"); ax2.set_ylabel("change in AUROC when the\nregion is set to zero", color=st.C_EVENT)
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.14))
    ax.set_title(f"({'abcdefghij'[n]})", loc="left", weight="bold")
    st.tidy(ax)
    fig.tight_layout()
    if out_png is None:
        return fig
    st.save(fig, out_png)
