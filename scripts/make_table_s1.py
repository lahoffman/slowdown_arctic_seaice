#!/usr/bin/env python3
"""
make_table_s1.py — rows of Table S1 (network setups and test skill) from the saved results.

For each network run: what it was given (read from its training files) and the median
test AUROC, AUPRC and F1 of the network, next to a logistic regression on sea ice extent
alone scored on the same test members. Runs that are not finished print "pending".

  python scripts/make_table_s1.py            # LaTeX rows + a markdown copy in results/table_s1_summary.md
"""
import sys
from pathlib import Path

import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from configs import paths

# results folder (old tag) -> run name used in the paper plan
RUNS = {
    "rel_base":                    "cnn_sstmap_slowdown_dt0",
    "rel_aux":                     "cnn_sstmap-sie_slowdown_dt0_sie-frozen",
    "cnn_sstmap-sie_slowdown_dt0": "cnn_sstmap-sie_slowdown_dt0",
    "rel_openwater":               "cnn_sstmap_slowdown_dt0_open-water-only",
    "rel_lag1":                    "cnn_sstmap_slowdown_dt1_input-year-before",
    "off1":                        "cnn_sstmap_slowdown_dt1",
    "off1_aux":                    "cnn_sstmap-sie_slowdown_dt1",
    "off1_pacific":                "cnn_sstmap-sie_slowdown_dt1_south-of-50N",
}


def inputs(tag):
    """Map and scalar input of a run, from the attributes of its first training file."""
    f = paths.tvt_split_path(0, tag)
    if not f.exists():
        return "?", "?"
    with xr.open_dataset(f) as ds:
        a = ds.attrs
    m = "JJA SST, year before" if int(a.get("sst_lag", 0)) else "JJA SST, input year"
    if str(a.get("openwater", "False")) in ("True", "1"):
        m += ", ice-covered cells zeroed"
    if float(a.get("mask_north", 0) or 0) > 0:
        m += f", south of {float(a['mask_north']):g}N only"
    return m, ("SIE anomaly" if str(a.get("aux", "none")) != "none" else "--")


def main():
    tex, md = [], ["| run | map input | scalar input | AUROC | AUPRC | F1 | AUROC, logistic on SIE |", "|---|---|---|---|---|---|---|"]
    for tag, name in RUNS.items():
        m, s = inputs(tag)
        f = paths.RESULTS_DIR / "baselines" / tag / "baselines_all_splits.nc"
        if f.exists():
            with xr.open_dataset(f) as ds:
                get = lambda metric, model: float(ds["metric_median"].sel(metric=metric, model=model))
                have_cnn = "cnn_median" in ds.model.values
                v = [f"{get(k, 'cnn_median'):.2f}" if have_cnn else "pending" for k in ("AUROC", "AUPRC", "F1")]
                v.append(f"{get('AUROC', 'logit_sie_anom'):.2f}")
        else:
            v = ["pending"] * 4
        tex.append(f"{name} & {m} & {s} & " + " & ".join(v) + r" \\")
        md.append(f"| `{name}` | {m} | {s} | " + " | ".join(v) + " |")
    out = paths.RESULTS_DIR / "table_s1_summary.md"
    out.write_text("\n".join(md) + "\n")
    print("\n".join(tex).replace("_", r"\_"), "\n\n" + "\n".join(md), f"\n\nsaved {out}")


if __name__ == "__main__":
    main()
