#!/usr/bin/env python3
"""
13_paper_figures.py — figures of the AIES manuscript that combine several experiments.

Reads results that already exist (no training, no regressions) and writes PNGs to
results/figures/diagnostics/, where make_figures_aies.py picks them up under their manuscript names.

  composites          the two slowdown predictors on the two trend windows, with composite SST
                      and relevance for the SST-map CNN on each window                         (Fig_3)
  inputs              which inputs carry information, window t+1 to t+10                      (Fig_4)
  observations        the observed record, logistic regression on SIE, OISST                  (Fig_5)
  cnn_variants        the CNN configurations on the window t+1 to t+10                        (Fig_S8)
  two_windows         same models on the two trend windows, and region occlusion              (Fig_S9)
  trend_regression    linear regression of the trend: SIE alone, and what each index adds     (Fig_S10)
  tails               slowdowns and rapid ice loss against trend length                       (Fig_S11)
  observations_ersst  as observations, with ERSSTv5                                           (Fig_S14)

  python scripts/13_paper_figures.py              # all
  python scripts/13_paper_figures.py inputs observations
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

from configs import paths
from src.plotting import aies, style as st

OUT = paths.FIGURES_DIR / "diagnostics"
BASE = paths.RESULTS_DIR / "baselines"
LENGTHS = (3, 5, 10)
TREND_CNN = "off1"                                                            # CNN that predicts the trend from the SST map alone
WINDOWS = {"window t to t+9": "rel_base", "window t+1 to t+10": "off1"}      # the SST-map CNN on each window


def table(tag):
    return xr.open_dataset(BASE / tag / "baselines_all_splits.nc").load()


def occlusion(tag):
    files = sorted((paths.RESULTS_DIR / "occlusion" / tag).glob("occlusion_split*.nc"))
    if not files:
        raise FileNotFoundError(f"results/occlusion/{tag}/occlusion_split*.nc (08_occlusion.py --tag {tag})")
    return xr.concat([xr.open_dataset(f).load() for f in files], dim="split")


def fig3():
    return aies.fig_inputs(table("off1")), "aies_inputs.png"                      # AUROC of each input and of the CNN (main Fig 3)


def inputs_with_occlusion():
    return aies.fig_inputs(table("off1"), occlusion("off1")), "aies_inputs_with_occlusion.png"      # the earlier two-panel version, kept


def xai_regions():
    """Main Fig 4: regions, the LRP-z map, and relevance and occlusion per region for the 45 CNNs. Also writes the numbers."""
    import netCDF4 as nc
    from scipy import stats
    from src.analysis.occlusion import NINO_REGIONS, REGIONS, region_mask
    files = sorted((paths.RESULTS_DIR / "xai_compare" / "off1").glob("xai_composites_split*_run*.nc"))
    if not files:
        raise FileNotFoundError("results/xai_compare/off1/xai_composites_split*_run*.nc (05b_xai_compare.py --tag off1)")
    with nc.Dataset(paths.LANDMASK_FILE) as g:
        ocean = np.array(g["landmask"][:]) != 1
    boxes = {r: REGIONS[r] for r in ("arctic", "north_pacific", "tropical_pacific", "north_atlantic")} | dict(NINO_REGIONS)
    regs = list(boxes) + ["not_arctic"]
    rel = {r: [] for r in regs}; signed = []
    for f in files:
        ds = xr.open_dataset(f); lat, lon = ds["lat"].values, ds["lon"].values
        a = np.abs(ds["lrp_z_tp_abs"].values)                                     # absolute relevance of each slowdown, averaged over slowdowns
        w = np.cos(np.deg2rad(lat))[:, None] * np.ones((1, len(lon))) * ocean
        a = np.clip(a / np.nanpercentile(a[ocean & (a != 0)], 99), 0, 1)           # units of the colour scale
        for r in regs:
            k = region_mask(lat, lon, r)
            rel[r].append(float((w * a)[k].sum() / w[k].sum()))
        signed.append(ds["lrp_z_tp"].values)
    m = np.mean(signed, axis=0); m = np.clip(m / np.nanpercentile(np.abs(m[ocean & (m != 0)]), 99), -1, 1)
    occ, occ_split = {}, {}
    for tag in ("off1", "off1_nino"):
        fs = sorted((paths.RESULTS_DIR / "occlusion" / tag).glob("occlusion_split*.nc"))
        if not fs:
            print(f"  no occlusion files for {tag}"); continue
        v = xr.concat([xr.open_dataset(f).load() for f in fs], dim="split")["value"].sel(metric="AUROC")
        for r in v["region"].values:
            if r in regs:
                d = v.sel(region=r) - v.sel(region="none")
                occ[r] = d.values.ravel(); occ_split[r] = d.median("run").values
    rel = {r: np.array(v) for r, v in rel.items()}
    lines = ["# Main Fig 4: LRP-z relevance and occlusion by region, 45 CNNs (JJA SST map, trend from year t+1)\n",
             "Relevance = area-weighted mean absolute relevance in the region, absolute value taken for each slowdown, each CNN's map scaled to its 99th percentile.\n",
             "| region | relevance, median over CNNs | lowest to highest | change in AUROC, median over CNNs | lowest to highest | p (t test over the nine splits) |", "|---|---|---|---|---|---|"]
    for r in regs:
        o = occ.get(r, np.array([np.nan])); s = occ_split.get(r, np.array([np.nan]))
        p = stats.ttest_1samp(s, 0.0).pvalue if np.isfinite(s).sum() > 1 else np.nan
        lines.append(f"| {r} | {np.median(rel[r]):.3f} | {rel[r].min():.3f} to {rel[r].max():.3f} | {np.nanmedian(o):+.4f} | {np.nanmin(o):+.4f} to {np.nanmax(o):+.4f} | {p:.3f} |")
    (OUT / "aies_xai_regions.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
    old = aies.fig_xai_regions(lat, lon, m, boxes, rel, occ)                      # earlier four-panel version with the Niño regions, kept
    old.savefig(OUT / "aies_xai_regions_with_nino.png", dpi=300, bbox_inches="tight")
    main = {r: boxes[r] for r in ("arctic", "north_pacific", "tropical_pacific", "north_atlantic")}
    return aies.fig_xai_regions_wide(lat, lon, m, main, rel, occ), "aies_xai_regions.png"


def relevance_two_groups():
    """Supplement: LRP-z relevance for correctly predicted slowdowns and for correctly predicted non-slowdowns, mean over the 45 CNNs."""
    import netCDF4 as nc
    from src.analysis.occlusion import NINO_REGIONS, REGIONS
    files = sorted((paths.RESULTS_DIR / "xai_compare" / "off1").glob("xai_composites_split*_run*.nc"))
    if not files:
        raise FileNotFoundError("results/xai_compare/off1/xai_composites_split*_run*.nc (05b_xai_compare.py --tag off1)")
    with nc.Dataset(paths.LANDMASK_FILE) as g:
        ocean = np.array(g["landmask"][:]) != 1
    boxes = {r: REGIONS[r] for r in ("arctic", "north_pacific", "tropical_pacific", "north_atlantic")} | dict(NINO_REGIONS)
    out = {}
    for key in ("lrp_z_tp", "lrp_z_tn"):
        stack = []
        for f in files:
            ds = xr.open_dataset(f); lat, lon = ds["lat"].values, ds["lon"].values
            if key not in ds:
                raise KeyError(f"{key} is not in {f.name}: rerun 05b_xai_compare.py --tag off1 for all splits and runs")
            stack.append(ds[key].values)
        m = np.nanmean(stack, axis=0)
        out[key] = np.clip(m / np.nanpercentile(np.abs(m[ocean & (m != 0)]), 99), -1, 1)
    r = np.corrcoef(out["lrp_z_tp"][ocean], out["lrp_z_tn"][ocean])[0, 1]
    ra = np.corrcoef(np.abs(out["lrp_z_tp"][ocean]), np.abs(out["lrp_z_tn"][ocean]))[0, 1]
    txt = (f"# LRP-z relevance, mean over {len(files)} CNNs: correctly predicted slowdowns and correctly predicted non-slowdowns\n\n"
           f"- correlation between the two maps over ocean grid cells: {r:+.2f}\n"
           f"- correlation between their absolute values: {ra:+.2f}\n")
    (OUT / "aies_relevance_two_groups.md").write_text(txt); print(txt)
    return aies.fig_relevance_two_groups(lat, lon, out["lrp_z_tp"], out["lrp_z_tn"], boxes), "aies_relevance_two_groups.png"


def trend_regression():
    resid = {w: xr.open_dataset(paths.RESULTS_DIR / "residual" / f"w{w}_off1" / "residual_skill.nc").load() for w in LENGTHS}
    return aies.fig_trend_regression(resid), "aies_trend_regression.png"


def s14():
    occ = {lab: occlusion(tag) for lab, tag in WINDOWS.items()}
    return aies.fig_models_two_windows(table("rel_base"), table("off1"), occ), "aies_models_two_windows.png"


def _observations(product):
    root = paths.RESULTS_DIR / "obs_predict" / "w10_off1"
    f = next((p for p in (root / product / "obs_predict_linear.nc", root / "obs_predict_linear.nc") if p.exists()), None)
    if f is None:
        raise FileNotFoundError(f"obs_predict_linear.nc under {root} (10_obs_baseline_predict.py --product {product})")
    return aies.fig_observations(xr.open_dataset(f).load())


def fig4():
    return _observations("oisst"), "aies_observations_oisst.png"


def s13():
    return _observations("ersst"), "aies_observations_ersst.png"


def slope_scores():
    """AUROC of the CNN that predicts the trend (SST map as its only input), scored as a classifier of each tail, one value per network. Also writes a summary."""
    from sklearn.metrics import roc_auc_score
    labels = paths.CESM2LE_SLOWDOWNS_DIR / "cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc"
    with xr.open_dataset(labels) as ds:
        sigma = float(np.nanmean(ds["sigma"].values))
    files = sorted((paths.RESULTS_DIR / "regression" / TREND_CNN).glob("pred_split*_run*.npz"))
    if not files:
        raise FileNotFoundError(f"results/regression/{TREND_CNN}/pred_split*_run*.npz (04_cesm2le_cnn_regress.py --tag {TREND_CNN})")
    slow, rapid = [], []
    for f in files:
        d = np.load(f)
        ok = np.isfinite(d["y_true"]) & np.isfinite(d["y_pred"])
        y, p = d["y_true"][ok], d["y_pred"][ok]
        slow.append(roc_auc_score(y > sigma, p))
        rapid.append(roc_auc_score(y < -sigma, -p))
    logit = lambda tag: table(tag)["metric_value"].sel(metric="AUROC", model="logit_sie_anom").values
    lines = ["# CNN with a slope output scored as a classifier (test AUROC, median)\n", "| tail | model | AUROC |", "|---|---|---|",
             f"| slowdown | CNN, slope output | {np.median(slow):.3f} |", f"| slowdown | logistic regression on SIE | {np.median(logit('off1')):.3f} |",
             f"| rapid ice loss | CNN, slope output | {np.median(rapid):.3f} |", f"| rapid ice loss | logistic regression on SIE | {np.median(logit('rile_w10_off1')):.3f} |"]
    (paths.RESULTS_DIR / "regression" / TREND_CNN / "slope_or_label_summary.md").write_text("\n".join(lines) + "\n")
    return np.array(slow), np.array(rapid)


def s1():
    cnn = lambda tag: table(tag)["metric_value"].sel(metric="AUROC", model="cnn_median").values
    rows = {"CNN, JJA SST map, trained on the slowdown label": cnn("off1"),
            "CNN, JJA SST map, trained to predict the trend": slope_scores()[0],
            "Logistic regression, September SIE": table("off1")["metric_value"].sel(metric="AUROC", model="logit_sie_anom").values}
    return aies.fig_cnn_variants(rows), "aies_cnn_variants.png"


def s6():
    tails = {"slowdown": {w: table(f"slow_w{w}_off1") for w in LENGTHS}}        # rapid ice loss (rile_w*_off1) is no longer shown
    return aies.fig_tails(tails), "aies_tails.png"


def _agreement(acc):
    """Mean pattern correlation between the composite relevance maps of the individual networks."""
    maps = np.stack(acc.lrp["TP"])
    flat = maps.reshape(len(maps), -1)
    c = np.corrcoef(flat[:, np.isfinite(flat).all(0)])
    return float(c[np.triu_indices(len(c), 1)].mean())


def _arctic_share(comp, north=65.0):
    """Share of the absolute composite relevance poleward of ``north``, weighted by cell area."""
    w = np.abs(comp["lrp"]) * np.cos(np.deg2rad(comp["lat"]))[:, None]
    return float(np.nansum(w[comp["lat"] >= north]) / np.nansum(w))


def _arctic_mean(comp, north=65.0):
    """Area-weighted mean of the signed composite relevance poleward of ``north``, as a share of the 97th percentile of its absolute value."""
    w = np.cos(np.deg2rad(comp["lat"]))[:, None] * np.isfinite(comp["lrp"])
    sel = comp["lat"] >= north
    return float(np.nansum((comp["lrp"] * w)[sel]) / np.nansum(w[sel]) / np.nanpercentile(np.abs(comp["lrp"]), 97))


def s9():
    import make_figure as mf
    args = {"window t to t+9": ["--tag", "rel_base"], "window t+1 to t+10": ["--tag", "off1", "--trend-offset", "1"]}
    accs = {k: mf.Data(mf.parse_args(v)).pass_over_splits()["acc"] for k, v in args.items()}
    comps = {k: a.result("TP", normalise=False) for k, a in accs.items()}
    fig, ratio = aies.fig_composite_before_after(*comps.values())                 # four maps; the AUROC panel is in the two-window figure
    lines = ["# Composite relevance for correctly predicted slowdowns, SST-map CNN on the two windows\n",
             "| | agreement between networks (mean pattern correlation) | share of absolute relevance north of 65N | mean relevance north of 65N (share of the 97th percentile) |", "|---|---|---|---|"]
    lines += [f"| {k} | {_agreement(accs[k]):.2f} | {_arctic_share(comps[k]):.2f} | {_arctic_mean(comps[k]):+.2f} |" for k in comps]
    lines.append(f"\nRelevance amplitude (97th percentile) on the second window as a share of the first: {ratio:.2f}")
    (OUT / "aies_fig3_composites.md").write_text("\n".join(lines) + "\n")
    return fig, "aies_composites_two_windows.png"


def composites_two_groups():
    """Supplement: composite SST input and LRP-z relevance for correctly predicted slowdowns and non-slowdowns (trend from year t+1)."""
    import make_figure as mf
    acc = mf.Data(mf.parse_args(["--tag", "off1", "--trend-offset", "1"])).pass_over_splits()["acc"]
    fig, stats = aies.fig_composites_two_groups(acc.result("TP", normalise=False), acc.result("TN", normalise=False))
    lines = ["# Composite SST and LRP-z relevance: correctly predicted slowdowns and correctly predicted non-slowdowns (SST-map CNN, trend from year t+1)\n"]
    lines += [f"- {k}: {v:+.2f}" for k, v in stats.items()]
    (OUT / "aies_composites_two_groups.md").write_text("\n".join(lines) + "\n"); print("\n".join(lines))
    return fig, "aies_composites_two_groups.png"


BUILDERS = {"inputs": fig3, "inputs_with_occlusion": inputs_with_occlusion, "xai_regions": xai_regions, "relevance_two_groups": relevance_two_groups, "composites_two_groups": composites_two_groups, "observations": fig4, "composites": s9, "cnn_variants": s1, "two_windows": s14, "trend_regression": trend_regression,
            "tails": s6,
            "observations_ersst": s13}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("figures", nargs="*", help="any of: " + " ".join(BUILDERS) + " (default: all)")
    a = p.parse_args()
    unknown = [f for f in a.figures if f not in BUILDERS]
    if unknown:
        p.error(f"unknown figure {unknown}; choose from {list(BUILDERS)}")
    st.paper_rc()
    OUT.mkdir(parents=True, exist_ok=True)
    for name in a.figures or BUILDERS:
        print(f"[{name}]", flush=True)
        try:
            fig, fname = BUILDERS[name]()
            fig.savefig(OUT / fname, dpi=300, bbox_inches="tight")
            print(f"  saved {OUT / fname}")
        except Exception as e:                          # one figure failing does not stop the rest
            print(f"  FAILED {name}: {type(e).__name__}: {e}")


if __name__ == "__main__":
    main()
