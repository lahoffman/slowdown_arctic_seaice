#!/usr/bin/env python3
"""
14_cesm2le_sie_for_cmip.py — write CESM2-LE September extent in the layout of the CMIP extent files,
so 12_cmip_sie_regressions.py can put CESM2-LE on the same figure (pass the file with --extra).

Output: results/cmip/sie_CESM2-LE_september.nc
"""
import sys
from pathlib import Path

import numpy as np
import xarray as xr

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from configs import paths
from src.analysis.baselines import load_sie_monthly_files


def main():
    sie, years = load_sie_monthly_files(str(paths.CESM2LE_AICE_DIR / "metrics"), "SEP", variable="sie",
                                        start_year=1990, end_year=2100)
    ds = xr.Dataset({"sie": (("member", "year", "month"), np.asarray(sie, np.float32)[:, :, None])},
                    coords={"member": [f"m{i + 1:03d}" for i in range(sie.shape[0])], "year": np.asarray(years, int), "month": [9]},
                    attrs={"model": "CESM2-LE", "forcing_group_size": 50,        # forced response removed per forcing group
                           "analysis_start": 1990, "last_window_start": 2030})   # the paper's starting years
    out = paths.RESULTS_DIR / "cmip" / "sie_CESM2-LE_september.nc"
    out.parent.mkdir(parents=True, exist_ok=True)
    ds.to_netcdf(out)
    print(f"{sie.shape[0]} members, {int(years[0])} to {int(years[-1])}, September mean 1990 to 2014: "
          f"{float(np.nanmean(sie[:, np.asarray(years) <= 2014])):.2f}\nsaved {out}")


if __name__ == "__main__":
    main()
