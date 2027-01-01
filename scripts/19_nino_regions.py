#!/usr/bin/env python3
"""
19_nino_regions.py — do the Niño regions matter for the CNN (JJA SST map, 10-year trend from year t+1)?

Three checks, for the Niño 1+2, 3, 3.4 and 4 boxes:
  1. relevance per ocean grid cell in each box for the four attribution methods (from the saved maps, no CNN is loaded);
  2. change in the CNN's AUROC when the box is set to zero (results/occlusion/off1_nino, from 08_occlusion.py);
  3. logistic regression with the Niño 3, Niño 4, cold tongue and warm pool indices (results/baselines/off1_nino, from 07_baselines.py).
A check whose files are missing is skipped.

Writes FIGURES_DIR/diagnostics/aies_nino_regions.png and aies_nino_regions.md

  python scripts/19_nino_regions.py
"""
import sys
from pathlib import Path

import netCDF4 as nc
import numpy as np
import xarray as xr
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs import paths
from src.analysis.occlusion import NINO_REGIONS, region_mask
from src.plotting import xai_compare as plot, style as st

TAG, NINO_TAG = "off1", "off1_nino"
METHODS = ["lrp_z", "lrp_a2b1", "deep_taylor", "input_x_gradient"]
INDICES = {"logit_nino34": "Niño 3.4", "logit_nino3": "Niño 3", "logit_nino4": "Niño 4", "logit_nino_ct": "cold tongue", "logit_nino_wp": "warm pool"}
OUT = paths.FIGURES_DIR / "diagnostics"


def p_t(d):
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    return stats.ttest_1samp(d, 0.0).pvalue if d.size > 1 and d.std() > 0 else np.nan


def med(v):
    return f"{np.nanmedian(v):.2f} ({np.nanmin(v):.2f} to {np.nanmax(v):.2f})"


def main():
    regs = list(NINO_REGIONS)
    files = sorted((paths.RESULTS_DIR / "xai_compare" / TAG).glob("xai_composites_split*_run*.nc"))
    with xr.open_dataset(files[0]) as d0:
        lat, lon = d0["lat"].values, d0["lon"].values
        var = "tp_abs" if f"{METHODS[0]}_tp_abs" in d0 else "tp"
    with nc.Dataset(paths.LANDMASK_FILE) as g:
        ocean = np.array(g["landmask"][:]) != 1
    masks = [region_mask(lat, lon, r) & ocean for r in regs]
    rel = {m: [] for m in METHODS}; maps = {m: [] for m in METHODS}
    for f in files:
        ds = xr.open_dataset(f)
        for m in METHODS:
            a = np.abs(ds[f"{m}_{var}"].values); ok = np.isfinite(a).all() and np.any(a != 0)
            rel[m].append([a[k].mean() / a[ocean].mean() if ok else np.nan for k in masks])
            if ok:
                maps[m].append(ds[f"{m}_tp"].values)
    rel = {m: np.array(v) for m, v in rel.items()}
    lines = ["# Niño regions and the CNN with the JJA SST map (10-year trend from year t+1)\n",
             "Ocean grid cells in each box: " + ", ".join(f"{r} {int(k.sum())}" for r, k in zip(regs, masks)) + f" of {int(ocean.sum())}.\n",
             "## 1. Mean absolute relevance per ocean grid cell, relative to all ocean grid cells (1 = the same). Median over CNNs (lowest to highest)\n",
             ("Absolute value taken for each slowdown, then averaged." if var == "tp_abs" else "From the signed composite.") + "\n",
             "| method | " + " | ".join(regs) + " |", "|---|" + "---|" * len(regs)]
    lines += [f"| {m} | " + " | ".join(med(rel[m][:, j]) for j in range(len(regs))) + " |" for m in METHODS]

    occ = np.full((len(files), len(regs)), np.nan)
    ofiles = sorted((paths.RESULTS_DIR / "occlusion" / NINO_TAG).glob("occlusion_split*.nc"))
    if ofiles:
        v = xr.concat([xr.open_dataset(f).load() for f in ofiles], dim="split")["value"].sel(metric="AUROC")
        d = v.sel(region=regs) - v.sel(region="none")                                   # (split, region, run)
        occ = d.transpose("split", "run", "region").values.reshape(-1, len(regs))
        lines += ["\n## 2. Change in the AUROC of the CNN when the box is set to zero\n",
                  "| box | median over the 45 CNNs | lowest to highest | mean over splits | p (t test over the nine splits, against zero) |", "|---|---|---|---|---|"]
        for j, r in enumerate(regs):
            s = d.sel(region=r).median("run").values
            lines.append(f"| {r} | {np.nanmedian(occ[:, j]):+.4f} | {np.nanmin(occ[:, j]):+.4f} to {np.nanmax(occ[:, j]):+.4f} | {np.nanmean(s):+.4f} | {p_t(s):.3f} |")
    else:
        lines.append(f"\n## 2. Occlusion: no files in results/occlusion/{NINO_TAG} (08_occlusion.py --tag {TAG} --out-tag {NINO_TAG} --regions {' '.join(regs)})")

    bfile = paths.RESULTS_DIR / "baselines" / NINO_TAG / "baselines_all_splits.nc"
    if bfile.exists():
        t = xr.open_dataset(bfile)["metric_value"].sel(metric="AUROC").load(); sie = t.sel(model="logit_sie_anom").values
        lines += ["\n## 3. Logistic regression, slowdowns in the 10-year trend from year t+1 (test AUROC, median over splits; paired t test over the nine splits)\n",
                  f"SIE alone: {np.median(sie):.3f}\n",
                  "| index | alone | difference from SIE (mean) | p | with SIE | difference from SIE (mean) | p |", "|---|---|---|---|---|---|---|"]
        for m, name in INDICES.items():
            row = f"| {name} |"
            for mm in (m, m.replace("logit_", "logit_sie_")):
                if mm in t.model.values:
                    x = t.sel(model=mm).values; row += f" {np.median(x):.3f} | {np.mean(x - sie):+.3f} | {p_t(x - sie):.3f} |"
                else:
                    row += " not run | | |"
            lines.append(row)
    else:
        lines.append(f"\n## 3. Logistic regression: {bfile} not found (07_baselines.py --tag {NINO_TAG})")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aies_nino_regions.md").write_text(text); print(text)

    st.paper_rc()
    used = [m for m in METHODS if maps[m]]
    plot.plot_xai_compare_all({m: np.mean(maps[m], axis=0) for m in used}, {m: len(maps[m]) for m in used}, {m: rel[m] for m in used}, occ, regs,
                              NINO_REGIONS, lat, lon, OUT / "aies_nino_regions.png", n_total=len(files))


if __name__ == "__main__":
    main()
