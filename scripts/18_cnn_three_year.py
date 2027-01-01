#!/usr/bin/env python3
"""
18_cnn_three_year.py — does the CNN for 3-year trends use the SST map differently from the CNN for 10-year trends?

Both CNNs take the JJA SST map of year t and predict a slowdown in the trend that starts in year t+1.
(a) test AUROC of the logistic regressions and the CNN for each trend length;
(b) change in the CNN's AUROC when one region of the SST map is set to zero.

Reads  results/baselines/{off1,off1_w3}/baselines_all_splits.nc and results/occlusion/{off1,off1_w3}/occlusion_split*.nc
Writes FIGURES_DIR/diagnostics/aies_three_year_cnn.png and aies_three_year_cnn.md

  python scripts/18_cnn_three_year.py
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs import paths
from src.plotting import aies, style as st

TAGS = {"10-year trend": "off1", "3-year trend": "off1_w3"}
REGIONS = ("arctic", "north_pacific", "tropical_pacific", "north_atlantic", "not_arctic")
OUT = paths.FIGURES_DIR / "diagnostics"


def table(tag):
    return xr.open_dataset(paths.RESULTS_DIR / "baselines" / tag / "baselines_all_splits.nc").load()


def occlusion(tag):
    files = sorted((paths.RESULTS_DIR / "occlusion" / tag).glob("occlusion_split*.nc"))
    return xr.concat([xr.open_dataset(f).load() for f in files], dim="split")


def p_t(d):
    """Two-sided t test of the nine values against zero."""
    d = np.asarray(d, float); d = d[np.isfinite(d)]
    return stats.ttest_1samp(d, 0.0).pvalue if d.size > 1 and d.std() > 0 else np.nan


def main():
    base = {k: table(t) for k, t in TAGS.items()}
    occ = {k: occlusion(t) for k, t in TAGS.items()}
    k10, k3 = TAGS
    models = {**aies.LOGISTIC, **aies.LOGISTIC_PAIRS, "cnn_median": "CNN, JJA SST map"}
    sie = "logit_sie_anom"
    lines = ["# CNN for 3-year trends compared to the CNN for 10-year trends (trend from year t+1, test members)\n",
             "p values are from paired t tests over the nine train-validate-test splits.\n",
             "## AUROC (median over splits), and each model against logistic regression on SIE for the same trend length\n",
             "| model | 10-year | difference from SIE (mean) | p | 3-year | difference from SIE (mean) | p |", "|---|---|---|---|---|---|---|"]
    for m, name in models.items():
        row = f"| {name} |"
        for k in (k10, k3):
            t = base[k]["metric_value"].sel(metric="AUROC")
            if m not in t.model.values:
                row += " | | |"; continue
            v, ref = t.sel(model=m).values, t.sel(model=sie).values
            row += f" {np.nanmedian(v):.3f} | " + ("reference | |" if m == sie else f"{np.nanmean(v - ref):+.3f} | {p_t(v - ref):.3f} |")
        lines.append(row)
    lines += ["\n## Change in the AUROC of the CNN when one region of the SST map is set to zero\n",
              "Median over the five seeds of each split, then over the nine splits. The last column tests whether the change differs between the two CNNs.\n",
              "| region | 10-year: median | mean | p (against zero) | 3-year: median | mean | p (against zero) | 3-year minus 10-year (mean) | p |", "|---|---|---|---|---|---|---|---|---|"]
    for r in REGIONS:
        d = {}
        for k in (k10, k3):
            v = occ[k]["value"].sel(metric="AUROC")
            d[k] = (v.sel(region=r) - v.sel(region="none")).median("run").values if r in v["region"].values else np.full(9, np.nan)
        diff = d[k3] - d[k10]
        lines.append(f"| {r} | " + " | ".join(f"{np.nanmedian(d[k]):+.3f} | {np.nanmean(d[k]):+.3f} | {p_t(d[k]):.3f}" for k in (k10, k3))
                     + f" | {np.nanmean(diff):+.3f} | {p_t(diff):.3f} |")
    text = "\n".join(lines) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aies_three_year_cnn.md").write_text(text); print(text)
    st.paper_rc()
    fig = aies.fig_models_two_windows(base[k10], base[k3], {k: occ[k] for k in (k10, k3)}, labels=(k10, k3))
    fig.savefig(OUT / "aies_three_year_cnn.png", dpi=200, bbox_inches="tight")
    print(f"saved {OUT / 'aies_three_year_cnn.png'}")


if __name__ == "__main__":
    main()
