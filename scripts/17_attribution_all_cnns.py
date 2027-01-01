#!/usr/bin/env python3
"""
17_attribution_all_cnns.py — the four attribution methods and occlusion for every CNN of a tag, in one figure.

Reads what 05b_xai_compare.py saved (no CNN is loaded, runs in seconds):
  results/xai_compare/<tag>/xai_composites_split{k}_run{r}.nc   map per method and CNN
  results/xai_compare/<tag>/xai_summary.md                      share per region and occlusion per CNN
Each share of absolute relevance is divided by the region's share of ocean grid cells. This gives the mean
absolute relevance per ocean grid cell in the region, relative to all ocean grid cells (1 = the same).
A CNN is left out of a method when its map for that method is empty or not a number.

Outputs: FIGURES_DIR/diagnostics/xai_compare_all_cnns_<tag>.png
         results/xai_compare/<tag>/xai_all_cnns_summary.md

Usage:
  python scripts/17_attribution_all_cnns.py --tag off1
"""

import argparse
import re
import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

REGIONS = ("arctic", "north_pacific", "tropical_pacific", "north_atlantic")
OCC = "**occlusion ΔAUROC**"


def read_summary(text: str):
    """xai_summary.md → {(split, run): {row name: [value per region]}}, area share per region, and method-to-method map correlations."""
    area = {r: float(a) for r, a in re.findall(r"(\w+) \(area ([\d.]+)\)", text.split("\n## split ")[1])}
    out, corr = {}, {}
    for block in text.split("\n## split ")[1:]:
        k, r = map(int, re.match(r"(\d+) run (\d+)", block).groups())
        top, _, bottom = block.partition("Inter-method")
        rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in top.splitlines() if line.startswith("| ")]
        out[(k, r)] = {c[0]: [float(v) for v in c[1:]] for c in rows if len(c) == len(area) + 1 and c[0] != "method"}
        tab = [[c.strip() for c in line.strip().strip("|").split("|")] for line in bottom.splitlines() if line.startswith("| ")]
        names = tab[0][1:] if tab else []
        corr[(k, r)] = {(c[0], names[j]): float(v) for c in tab[1:] if c[0] in names for j, v in enumerate(c[1:])}
    return out, area, corr


def mean_maps(files, methods, group="tp"):
    """Mean over CNNs of each CNN's normalised composite; returns maps, count per method, lat, lon.

    group: "tp" for correctly predicted slowdowns, "tn" for correctly predicted non-slowdowns.
    """
    import xarray as xr
    acc = {m: [] for m in methods}; lat = lon = None
    for f in files:
        ds = xr.open_dataset(f); lat, lon = ds["lat"].values, ds["lon"].values
        for m in methods:
            if f"{m}_{group}" in ds:
                a = ds[f"{m}_{group}"].values
                if np.isfinite(a).all() and np.any(a != 0):
                    acc[m].append(a)
    return {m: np.mean(v, axis=0) for m, v in acc.items() if v}, {m: len(v) for m, v in acc.items()}, lat, lon


def regional_means(files, methods, masks, ocean, weights, var="tp"):
    """Mean absolute relevance in each region relative to all ocean cells, per CNN, from the saved maps → {method: (CNN, region)}.

    var: "tp" for the signed composite over slowdowns, "tp_abs" for the absolute relevance of each slowdown averaged over slowdowns.
    """
    import xarray as xr
    out = {m: [] for m in methods}
    w = weights * ocean
    for f in files:
        ds = xr.open_dataset(f)
        for m in methods:
            a = np.abs(ds[f"{m}_{var}"].values) if f"{m}_{var}" in ds else np.full(ocean.shape, np.nan)
            ok = np.isfinite(a).all() and np.any(a != 0)
            out[m].append([(w * a)[k].sum() / w[k].sum() / ((w * a).sum() / w.sum()) if ok else np.nan for k in masks])
    return {m: np.array(v) for m, v in out.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--methods", nargs="+", default=["lrp_z", "lrp_a2b1", "deep_taylor", "input_x_gradient"])
    a = p.parse_args()
    from configs import paths
    import netCDF4 as nc
    from src.analysis.occlusion import REGIONS as BOXES, region_mask
    from src.plotting import xai_compare as plot, style as st

    d = paths.RESULTS_DIR / "xai_compare" / a.tag
    rows, area, corr = read_summary((d / "xai_summary.md").read_text())
    files = sorted(d.glob("xai_composites_split*_run*.nc"))
    maps_, n_used, lat, lon = mean_maps(files, a.methods)
    methods = [m for m in a.methods if m in maps_]
    cnns = sorted(rows)
    share = {m: np.array([rows[c].get(m, [np.nan] * len(area)) for c in cnns]) for m in methods}
    with nc.Dataset(paths.LANDMASK_FILE) as g:
        ocean = np.array(g["landmask"][:]) != 1
    cells = np.array([(ocean & region_mask(lat, lon, r)).sum() / ocean.sum() for r in area])       # share of ocean grid cells in each region
    rel = {m: share[m] / cells for m in methods}
    masks = [region_mask(lat, lon, r) for r in area]
    by_area = regional_means(files, methods, masks, ocean, np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon))))     # weighted by cell area
    by_cell = regional_means(files, methods, masks, ocean, np.ones(ocean.shape))                                       # check of the table above
    import xarray as xr
    with xr.open_dataset(files[0]) as d0:
        per_slowdown = any(f"{m}_tp_abs" in d0 for m in methods)                 # saved by 05b_xai_compare.py from 31 December on
    if per_slowdown:
        abs_cell = regional_means(files, methods, masks, ocean, np.ones(ocean.shape), "tp_abs")
        abs_area = regional_means(files, methods, masks, ocean, np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon))), "tp_abs")
    occ = np.array([rows[c].get(OCC, [np.nan] * len(area)) for c in cnns])

    lines = [f"# Attribution methods and occlusion, all CNNs of `{a.tag}`\n",
             f"{len(files)} map files, {len(cnns)} CNNs in xai_summary.md.\n",
             "Median over CNNs (lowest to highest).\n",
             "Share of ocean grid cells in each region: " + ", ".join(f"{r} {c:.3f}" for r, c in zip(area, cells))
             + ". Share of ocean area: " + ", ".join(f"{r} {area[r]:.2f}" for r in area) + ".\n",
             "## Signed composite over slowdowns, then the absolute value: mean per ocean grid cell in the region, relative to all ocean grid cells (1 = the same)\n",
             "| | CNNs used | " + " | ".join(area) + " |", "|---|---|" + "---|" * len(area)]
    for m in methods:
        v = rel[m]; n = int(np.isfinite(v).all(axis=1).sum())
        lines.append(f"| {m} | {n} | " + " | ".join(f"{np.nanmedian(v[:, j]):.2f} ({np.nanmin(v[:, j]):.2f} to {np.nanmax(v[:, j]):.2f})" for j in range(len(area))) + " |")
    tables = [("Same, weighted by the area of each grid cell (from the saved maps, which are capped at their 99th percentile)", by_area),
              ("Check: per grid cell again, from the saved maps (should be close to the first table)", by_cell)]
    if per_slowdown:
        tables = [("Absolute relevance of each slowdown, then the mean over slowdowns: mean per ocean grid cell in the region, relative to all ocean grid cells (shown in the figure)", abs_cell),
                  ("Same, weighted by the area of each grid cell", abs_area)] + tables
    for title, tab in tables:
        lines += [f"\n## {title}\n", "| | " + " | ".join(area) + " |", "|---|" + "---|" * len(area)]
        for m in methods:
            v = tab[m]
            lines.append(f"| {m} | " + " | ".join(f"{np.nanmedian(v[:, j]):.2f} ({np.nanmin(v[:, j]):.2f} to {np.nanmax(v[:, j]):.2f})" for j in range(len(area))) + " |")
    lines += ["\n## Share of absolute relevance inside the region (summed over grid cells), and occlusion\n",
              "| | CNNs used | " + " | ".join(area) + " |", "|---|---|" + "---|" * len(area)]
    for m in methods:
        v = share[m]; n = int(np.isfinite(v).all(axis=1).sum())
        lines.append(f"| {m} | {n} | " + " | ".join(f"{np.nanmedian(v[:, j]):.2f} ({np.nanmin(v[:, j]):.2f} to {np.nanmax(v[:, j]):.2f})" for j in range(len(area))) + " |")
    lines.append(f"| change in AUROC, region set to zero | {int(np.isfinite(occ).all(axis=1).sum())} | "
                 + " | ".join(f"{np.nanmedian(occ[:, j]):+.3f} ({np.nanmin(occ[:, j]):+.3f} to {np.nanmax(occ[:, j]):+.3f})" for j in range(len(area))) + " |")
    left_out = {m: [f"split {k} run {r}" for (k, r) in cnns if not np.isfinite(rows[(k, r)].get(m, [np.nan])).all()] for m in methods}
    lines.append("\nCNNs left out of a method (no result): " + "; ".join(f"{m}: {', '.join(v) if v else 'none'}" for m, v in left_out.items()) + "\n")
    lines.append("Correlation between the maps of two methods for the same CNN, median over CNNs (lowest to highest):\n")
    for i, m1 in enumerate(methods):
        for m2 in methods[i + 1:]:
            v = np.array([corr[c].get((m1, m2), np.nan) for c in cnns]); v = v[np.isfinite(v)]
            if v.size:
                lines.append(f"- {m1} and {m2}: {np.median(v):.2f} ({v.min():.2f} to {v.max():.2f}), {v.size} CNNs")
    md = "\n".join(lines) + "\n"
    (d / "xai_all_cnns_summary.md").write_text(md); print(md)

    st.paper_rc()
    out, boxes = paths.FIGURES_DIR / "diagnostics", {r: BOXES[r] for r in area}
    area_kw = dict(ylabel="area-weighted mean absolute relevance\n(1 = mean over the whole ocean)", ref_label="mean over the whole ocean")
    if per_slowdown:                                                             # every version is drawn, so any of them can be used
        plot.plot_xai_compare_all(maps_, n_used, abs_area, occ, list(area), boxes, lat, lon, out / f"xai_compare_all_cnns_{a.tag}.png", n_total=len(cnns), **area_kw)
        plot.plot_xai_compare_all(maps_, n_used, abs_cell, occ, list(area), boxes, lat, lon, out / f"xai_compare_all_cnns_{a.tag}_per_grid_cell.png", n_total=len(cnns))
        plot.plot_xai_compare_all(maps_, n_used, rel, occ, list(area), boxes, lat, lon, out / f"xai_compare_all_cnns_{a.tag}_signed_composite.png", n_total=len(cnns))
        with xr.open_dataset(files[0]) as d0:
            has_tn = any(f"{m}_tn_abs" in d0 for m in methods)
        if has_tn:                                                               # correctly predicted non-slowdowns, same layout
            maps_tn, n_tn, _, _ = mean_maps(files, methods, "tn")
            ones, cosw = np.ones(ocean.shape), np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon)))
            tn_area, tn_cell = regional_means(files, methods, masks, ocean, cosw, "tn_abs"), regional_means(files, methods, masks, ocean, ones, "tn_abs")
            extra = []
            for title, tab in (("Correctly predicted non-slowdowns: absolute relevance of each sample, weighted by the area of each grid cell, relative to the whole ocean", tn_area),
                               ("Correctly predicted non-slowdowns: same, per ocean grid cell", tn_cell)):
                extra += [f"\n## {title}\n", "| | " + " | ".join(area) + " |", "|---|" + "---|" * len(area)]
                extra += [f"| {m} | " + " | ".join(f"{np.nanmedian(tab[m][:, j]):.2f} ({np.nanmin(tab[m][:, j]):.2f} to {np.nanmax(tab[m][:, j]):.2f})" for j in range(len(area))) + " |" for m in methods]
            with open(d / "xai_all_cnns_summary.md", "a") as fh:
                fh.write("\n".join(extra) + "\n")
            print("\n".join(extra))
            plot.plot_xai_compare_all({m: maps_tn[m] for m in methods if m in maps_tn}, n_tn, tn_area, occ, list(area), boxes, lat, lon,
                                      out / f"xai_compare_all_cnns_{a.tag}_true_negatives.png", n_total=len(cnns), **area_kw)
    else:
        plot.plot_xai_compare_all(maps_, n_used, rel, occ, list(area), boxes, lat, lon, out / f"xai_compare_all_cnns_{a.tag}.png", n_total=len(cnns))


if __name__ == "__main__":
    main()
