#!/usr/bin/env python3
"""
17_attribution_all_cnns.py — the four attribution methods and occlusion for every CNN of a tag, in one figure.

Reads what 05b_xai_compare.py saved (no CNN is loaded, runs in seconds):
  results/xai_compare/<tag>/xai_composites_split{k}_run{r}.nc   map per method and CNN
  results/xai_compare/<tag>/xai_summary.md                      share per region and occlusion per CNN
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


def mean_maps(files, methods):
    """Mean over CNNs of each CNN's normalised composite over correctly predicted slowdowns; returns maps, count per method, lat, lon."""
    import xarray as xr
    acc = {m: [] for m in methods}; lat = lon = None
    for f in files:
        ds = xr.open_dataset(f); lat, lon = ds["lat"].values, ds["lon"].values
        for m in methods:
            if f"{m}_tp" in ds:
                a = ds[f"{m}_tp"].values
                if np.isfinite(a).all() and np.any(a != 0):
                    acc[m].append(a)
    return {m: np.mean(v, axis=0) for m, v in acc.items() if v}, {m: len(v) for m, v in acc.items()}, lat, lon


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--tag", required=True)
    p.add_argument("--methods", nargs="+", default=["lrp_z", "lrp_a2b1", "deep_taylor", "input_x_gradient"])
    a = p.parse_args()
    from configs import paths
    from src.analysis.occlusion import REGIONS as BOXES
    from src.plotting import xai_compare as plot, style as st

    d = paths.RESULTS_DIR / "xai_compare" / a.tag
    rows, area, corr = read_summary((d / "xai_summary.md").read_text())
    files = sorted(d.glob("xai_composites_split*_run*.nc"))
    maps_, n_used, lat, lon = mean_maps(files, a.methods)
    methods = [m for m in a.methods if m in maps_]
    cnns = sorted(rows)
    share = {m: np.array([rows[c].get(m, [np.nan] * len(area)) for c in cnns]) for m in methods}
    occ = np.array([rows[c].get(OCC, [np.nan] * len(area)) for c in cnns])

    lines = [f"# Attribution methods and occlusion, all CNNs of `{a.tag}`\n",
             f"{len(files)} map files, {len(cnns)} CNNs in xai_summary.md.\n",
             "Median over CNNs (lowest to highest). Share = share of absolute relevance inside the region.\n",
             "| | CNNs used | " + " | ".join(f"{r} (area {area[r]:.2f})" for r in area) + " |", "|---|---|" + "---|" * len(area)]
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
    plot.plot_xai_compare_all(maps_, n_used, share, occ, area, {r: BOXES[r] for r in area}, lat, lon,
                              paths.FIGURES_DIR / "diagnostics" / f"xai_compare_all_cnns_{a.tag}.png", n_total=len(cnns))


if __name__ == "__main__":
    main()
