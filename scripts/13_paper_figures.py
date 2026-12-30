#!/usr/bin/env python3
"""
13_paper_figures.py — the main-text figures of the AIES manuscript that combine several experiments.

Reads results that already exist (no training, no regressions) and writes PNGs to
results/figures/diagnostics/, where make_figures_aies.py picks them up.

  fig3   composite SST and relevance, network on window t to t+9 against t+1 to t+10, one colour scale
  fig4   test AUROC of the logistic regressions and the networks on both windows
  fig5   what each index adds to SIE, and both tails at 3, 5 and 10 years
  fig6   the observed record, logistic regression on SIE
  slope  network predicting the slope against network predicting yes or no (also writes a summary)

  python scripts/13_paper_figures.py                 # all
  python scripts/13_paper_figures.py fig4 fig5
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


def table(tag):
    return xr.open_dataset(BASE / tag / "baselines_all_splits.nc").load()


def _agreement(acc):
    """Mean pattern correlation between the composite relevance maps of the individual networks."""
    maps = np.stack(acc.lrp["TP"])
    flat = maps.reshape(len(maps), -1)
    c = np.corrcoef(flat[:, np.isfinite(flat).all(0)])
    return float(c[np.triu_indices(len(c), 1)].mean())


def _arctic_share(comp, north=65.0):
    """Share of the absolute composite relevance that lies poleward of ``north``, weighted by cell area."""
    w = np.abs(comp["lrp"]) * np.cos(np.deg2rad(comp["lat"]))[:, None]
    return float(np.nansum(w[comp["lat"] >= north]) / np.nansum(w))


def fig3():
    import make_figure as mf
    accs = {"window t to t+9": mf.Data(mf.parse_args(["--tag", "rel_base"])).pass_over_splits()["acc"],
            "window t+1 to t+10": mf.Data(mf.parse_args(["--tag", "off1", "--trend-offset", "1"])).pass_over_splits()["acc"]}
    comps = {k: a.result("TP", normalise=False) for k, a in accs.items()}
    fig, ratio = aies.fig_composite_before_after(*comps.values())
    lines = ["# Composite relevance for correctly predicted slowdowns, experiments 3 and 7\n",
             "| | agreement between networks (mean pattern correlation) | share of relevance north of 65N |", "|---|---|---|"]
    lines += [f"| {k} | {_agreement(accs[k]):.2f} | {_arctic_share(comps[k]):.2f} |" for k in comps]
    lines.append(f"\nRelevance amplitude (97th percentile) on the second window as a share of the first: {ratio:.2f}")
    (OUT / "aies_fig3_composites.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return fig, "aies_fig3_composites.png"


def fig4():
    after = {"CNN, SST map": table("off1"), "CNN, SST map and SIE": table("off1_aux"),
             "CNN, SST map south of 50°N and SIE": table("off1_pacific")}
    return aies.fig_skill_before_after(table("rel_base"), after), "aies_fig4_skill.png"


def fig5():
    resid = {w: xr.open_dataset(paths.RESULTS_DIR / "residual" / f"w{w}_off1" / "residual_skill.nc").load() for w in LENGTHS}
    tails = {"slowdown": {w: table(f"slow_w{w}_off1") for w in LENGTHS},
             "rapid loss": {w: table(f"rile_w{w}_off1") for w in LENGTHS}}
    return aies.fig_what_adds(resid, tails), "aies_fig5_what_adds.png"


def fig6(product="oisst"):
    root = paths.RESULTS_DIR / "obs_predict" / "w10_off1"
    f = next((p for p in (root / product / "obs_predict_linear.nc", root / "obs_predict_linear.nc") if p.exists()), None)
    if f is None:
        raise FileNotFoundError(f"obs_predict_linear.nc under {root} (10_obs_baseline_predict.py --product {product})")
    return aies.fig_observations(xr.open_dataset(f).load()), "aies_fig6_observations.png"


def slope():
    """Score the slope network as a classifier of each tail and set it beside the yes-or-no network."""
    from sklearn.metrics import roc_auc_score
    labels = paths.CESM2LE_SLOWDOWNS_DIR / "cesm2le_sie_slowdown_relative_SEP_w10_s1_group_off1_1990-2100.nc"
    with xr.open_dataset(labels) as ds:
        sigma = float(np.nanmean(ds["sigma"].values))
    files = sorted((paths.RESULTS_DIR / "regression" / "off1_aux").glob("pred_split*_run*.npz"))
    if not files:
        raise FileNotFoundError("results/regression/off1_aux/pred_split*_run*.npz (04_cesm2le_cnn_regress.py)")
    slow, rapid = [], []
    for f in files:
        d = np.load(f)
        ok = np.isfinite(d["y_true"]) & np.isfinite(d["y_pred"])
        y, p = d["y_true"][ok], d["y_pred"][ok]
        slow.append(roc_auc_score(y > sigma, p))
        rapid.append(roc_auc_score(y < -sigma, -p))
    yes_no = table("off1_aux")["metric_value"].sel(metric="AUROC")
    runs = [m for m in yes_no.model.values if str(m).startswith("cnn_run")]
    auroc = lambda t: t["metric_value"].sel(metric="AUROC", model="logit_sie_anom").values
    scores = {"slowdown": {"CNN, yes or no": yes_no.sel(model=runs).values.ravel(), "CNN, slope": np.array(slow),
                           "Logistic on SIE": auroc(table("off1"))},
              "rapid loss": {"CNN, slope": np.array(rapid), "Logistic on SIE": auroc(table("rile_w10_off1"))}}
    lines = ["# Slope network scored as a classifier (test AUROC, median)\n", "| tail | model | AUROC | networks or splits |", "|---|---|---|---|"]
    lines += [f"| {tail} | {k} | {np.nanmedian(v):.3f} | {np.size(v)} |" for tail, rows in scores.items() for k, v in rows.items()]
    lines.append("\nNo network was trained on the rapid loss label, so that row is missing by design.")
    out = paths.RESULTS_DIR / "regression" / "off1_aux" / "slope_or_label_summary.md"
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return aies.fig_slope_or_label(scores), "aies_slope_or_label.png"


BUILDERS = {"fig3": fig3, "fig4": fig4, "fig5": fig5, "fig6": fig6, "slope": slope}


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
