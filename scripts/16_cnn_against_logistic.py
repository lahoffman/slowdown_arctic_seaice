#!/usr/bin/env python3
"""
16_cnn_against_logistic.py — paired tests for every comparison between models or inputs in the figures.

Each comparison uses the nine train-validate-test splits, which have the same test members for both models,
so the test is a paired t-test (two-sided) on the nine differences. The Wilcoxon signed-rank p is kept in a
last column for reference. Many tests are run, so single values near 0.05 should not be read as findings.

Writes results/figures/diagnostics/aies_paired_tests.md (synced with the other summaries) and prints it.

  python scripts/16_cnn_against_logistic.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs import paths

BASE = paths.RESULTS_DIR / "baselines"
OUT = paths.FIGURES_DIR / "diagnostics" / "aies_paired_tests.md"
SIE = "logit_sie_anom"
NAMES = {"logit_sie_anom": "SIE", "logit_arctic_sst": "Arctic SST index", "logit_nino34": "Niño 3.4", "logit_ipo": "IPO", "logit_amo": "AMO",
         "logit_sie_arctic": "SIE and Arctic SST index", "logit_sie_nino34": "SIE and Niño 3.4", "logit_sie_ipo": "SIE and IPO",
         "logit_sie_amo": "SIE and AMO", "cnn_median": "CNN, JJA SST map"}
LENGTHS = (10, 5, 3)


def auroc(tag):
    """Test AUROC as (model, split) for one results folder."""
    return xr.open_dataset(BASE / tag / "baselines_all_splits.nc")["metric_value"].sel(metric="AUROC").load()


def paired(x, y=None):
    """Mean and median difference, how often x is higher, the two-sided paired t-test p and the Wilcoxon p (x against y, or x against zero)."""
    d = np.asarray(x, float) - (0.0 if y is None else np.asarray(y, float))
    d = d[np.isfinite(d)]
    pt = stats.ttest_1samp(d, 0.0).pvalue if d.size > 1 and d.std() > 0 else np.nan
    try:
        pw = stats.wilcoxon(d).pvalue
    except ValueError:                       # all differences are zero
        pw = np.nan
    return f"{d.mean():+.3f} | {np.median(d):+.3f} | {(d > 0).sum()} of {d.size} | {pt:.3f} | {pw:.3f}"


def against_sie(tag, models=NAMES):
    """One row per model: median AUROC and the paired comparison with logistic regression on SIE."""
    tab = auroc(tag)
    rows = ["| model | median AUROC | mean difference from SIE | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |", "|---|---|---|---|---|---|---|"]
    for m, name in models.items():
        if m in tab.model.values:
            v = tab.sel(model=m).values
            rows.append(f"| {name} | {np.median(v):.3f} | " + ("reference | | | | |" if m == SIE else paired(v, tab.sel(model=SIE).values) + " |"))
    return rows


def section(title, build):
    """Run one block of tests; a missing file skips that block only."""
    try:
        return [f"\n## {title}\n"] + build()
    except Exception as e:
        return [f"\n## {title}\n", f"not available: {type(e).__name__}: {e}"]


def cnn_configurations():
    sie = auroc("off1").sel(model=SIE).values
    rows = ["| model | median AUROC | mean difference from logistic regression on SIE | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |", "|---|---|---|---|---|---|---|"]
    for name, tag in (("CNN, JJA SST map, trained on the slowdown label", "off1"),):
        v = auroc(tag).sel(model="cnn_median").values
        rows.append(f"| {name} | {np.median(v):.3f} | {paired(v, sie)} |")
    by_split = {}                                                        # the CNN that predicts the trend, scored as a slowdown classifier
    from sklearn.metrics import roc_auc_score
    with xr.open_dataset(paths.CESM2LE_SLOWDOWNS_DIR / "cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc") as ds:
        sigma = float(np.nanmean(ds["sigma"].values))
    for f in sorted((paths.RESULTS_DIR / "regression" / "off1").glob("pred_split*_run*.npz")):
        d = np.load(f); ok = np.isfinite(d["y_true"]) & np.isfinite(d["y_pred"])
        by_split.setdefault(int(re.search(r"split(\d+)", f.name).group(1)), []).append(roc_auc_score(d["y_true"][ok] > sigma, d["y_pred"][ok]))
    if len(by_split) == sie.size:
        v = np.array([np.median(by_split[k]) for k in sorted(by_split)])
        rows.append(f"| CNN, JJA SST map, trained to predict the trend | {np.median(v):.3f} | {paired(v, sie)} |")
        rows.append(f"\n{sum(len(v) for v in by_split.values())} CNNs trained to predict the trend were found (45 when the run is complete).")
    else:
        rows.append(f"\nCNN trained to predict the trend: predictions found for {len(by_split)} of {sie.size} splits, so it is not tested yet.")
    return rows


def added_r2():
    rows = ["| trend length | input | measure | median over splits | mean | median | splits where it is positive | p (t-test, against zero) | p (Wilcoxon) |", "|---|---|---|---|---|---|---|---|---|"]
    for w in LENGTHS:
        ds = xr.open_dataset(paths.RESULTS_DIR / "residual" / f"w{w}_off1" / "residual_skill.nc").load()
        rows.append(f"| {w} yr | SIE | R² of the regression on SIE alone | {np.median(ds['r2_sie'].values):.3f} | {paired(ds['r2_sie'].values)} |")
        for s in ("arctic", "nino34", "ipo", "amo"):
            if "ve_index" in ds:                                         # Hoffman, Mazloff et al. (2025), Eq. 2
                for var, what in (("ve_index", f"variance explained by {s} in the regression on SIE and {s}"), ("ve_sie", f"variance explained by SIE in the regression on SIE and {s}")):
                    d = ds[var].sel(timing="onset", set=s).values
                    rows.append(f"| {w} yr | {s} | {what} | {np.median(d):.3f} | {paired(d)} |")
            d = (ds["r2_sie_plus"].sel(timing="onset", set=s) - ds["r2_sie"]).values
            rows.append(f"| {w} yr | {s} | R² added to SIE alone (earlier measure) | {np.median(d):.3f} | {paired(d)} |")
        if "ve_all" in ds:                                               # one regression with SIE and every index together
            rows.append(f"| {w} yr | all | R² of one regression on SIE and all four indices | {np.median(ds['r2_all'].values):.3f} | {paired(ds['r2_all'].values)} |")
            for s in ds["input"].values:
                d = ds["ve_all"].sel(input=s).values
                rows.append(f"| {w} yr | {s} | variance explained by {s} in the regression on SIE and all four indices | {np.median(d):.3f} | {paired(d)} |")
    return rows


def class_weights():
    """Logistic regressions refitted with the CNN's extra weight of 1.5 on slowdowns, against the ones shown so far."""
    old, new = auroc("off1"), auroc("off1_weight15")
    rows = ["| model | median AUROC, balanced weights | median AUROC, with the factor of 1.5 | mean difference | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |", "|---|---|---|---|---|---|---|---|"]
    for m, name in NAMES.items():
        if m != "cnn_median" and m in old.model.values and m in new.model.values:
            a, b = old.sel(model=m).values, new.sel(model=m).values
            rows.append(f"| {name} | {np.median(a):.3f} | {np.median(b):.3f} | {paired(b, a)} |")
    if "cnn_median" in new.model.values:
        rows += ["", "CNN against the logistic regression on SIE with the factor of 1.5:", "", f"| {paired(new.sel(model='cnn_median').values, new.sel(model=SIE).values)} |"]
    return rows


def tails():
    rows = ["| target | trend length | model | median AUROC | mean difference from SIE | median difference | splits where it is higher | p (t-test) | p (Wilcoxon) |", "|---|---|---|---|---|---|---|---|---|"]
    for name, stem in (("slowdown", "slow"),):
        for w in LENGTHS:
            tab = auroc(f"{stem}_w{w}_off1")
            for m in ("logit_arctic_sst", "logit_nino34", "logit_ipo", "logit_amo", "logit_sie_ipo"):
                if m in tab.model.values:
                    v = tab.sel(model=m).values
                    rows.append(f"| {name} | {w} yr | {NAMES[m]} | {np.median(v):.3f} | {paired(v, tab.sel(model=SIE).values)} |")
    return rows


def occlusion():
    rows = ["| CNN trained on | region set to zero | mean change in AUROC | median change | splits where AUROC rises | p (t-test, against zero) | p (Wilcoxon) |", "|---|---|---|---|---|---|---|"]
    for name, tag in (("trend from year t", "rel_base"), ("trend from year t+1", "off1")):
        files = sorted((paths.RESULTS_DIR / "occlusion" / tag).glob("occlusion_split*.nc"))
        v = xr.concat([xr.open_dataset(f)["value"].sel(metric="AUROC").load() for f in files], dim="split")
        for r in [r for r in ("arctic", "north_pacific", "tropical_pacific", "north_atlantic", "not_arctic") if r in v["region"].values]:
            d = (v.sel(region=r) - v.sel(region="none")).median("run").values        # one value per split
            rows.append(f"| {name} | {r} | {paired(d)} |")
    return rows


def main():
    lines = ["# Paired tests for the comparisons shown in the figures\n",
             "Paired t-test, two-sided, over the nine train-validate-test splits (same test members for both models). "
             "The Wilcoxon signed-rank p is given in the last column for reference. Many tests are run here, so values near 0.05 are not findings."]
    lines += section("Fig 4a and Fig 3a. Slowdowns, trend initialized from year t+1: each model against logistic regression on SIE", lambda: against_sie("off1"))
    lines += section("Fig 3a and Fig S9a. Slowdowns, trend initialized from year t: each model against logistic regression on SIE", lambda: against_sie("rel_base"))
    lines += section("Fig S8. CNN configurations, trend initialized from year t+1", cnn_configurations)
    lines += section("Fig S10. Linear regression of the trend: variance explained by SIE and by each SST index", added_r2)
    lines += section("Fig S11. Trend length: each input against SIE alone", tails)
    lines += section("Logistic regressions with the same class weights as the CNN (extra factor of 1.5 on slowdowns)", class_weights)
    lines += section("Fig 4b and Fig S9b. Region of the SST map set to zero (median over the five seeds of each split)", occlusion)
    text = "\n".join(lines) + "\n"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    print(text)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
