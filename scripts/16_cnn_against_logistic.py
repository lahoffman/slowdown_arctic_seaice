#!/usr/bin/env python3
"""
16_cnn_against_logistic.py — is the CNN with the SST map more skillful than logistic regression on September SIE?

Paired comparison of test AUROC over the nine train-validate-test splits (the same test members for both models).
Prints the per-split values, the difference, and two paired tests (Wilcoxon signed-rank and t-test).

  python scripts/16_cnn_against_logistic.py                 # trend window t+1 to t+10
  python scripts/16_cnn_against_logistic.py --tag rel_base  # trend window t to t+9
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import xarray as xr
from scipy import stats

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
from configs import paths


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tag", default="off1")
    p.add_argument("--a", default="cnn_median")
    p.add_argument("--b", default="logit_sie_anom")
    a = p.parse_args()
    tab = xr.open_dataset(paths.RESULTS_DIR / "baselines" / a.tag / "baselines_all_splits.nc")["metric_value"].sel(metric="AUROC")
    x, y = tab.sel(model=a.a).values.ravel(), tab.sel(model=a.b).values.ravel()
    d = x - y
    print(f"tag {a.tag}: test AUROC per split")
    print(f"  {a.a:16s}", np.round(x, 3), f"median {np.median(x):.3f}")
    print(f"  {a.b:16s}", np.round(y, 3), f"median {np.median(y):.3f}")
    print(f"  difference       ", np.round(d, 3), f"median {np.median(d):+.3f}, {a.a} higher in {(d > 0).sum()} of {d.size} splits")
    print(f"  Wilcoxon signed-rank, two-sided: p = {stats.wilcoxon(x, y).pvalue:.3f}")
    print(f"  paired t-test, two-sided:        p = {stats.ttest_rel(x, y).pvalue:.3f}")


if __name__ == "__main__":
    main()
