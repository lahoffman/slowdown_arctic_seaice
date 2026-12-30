#!/usr/bin/env python3
"""
12_cmip_sie_regressions.py — does September extent in the starting year predict the ten-year trend that
follows, in each CMIP model? Regression only, extent as the only input.

Reads the per-model extent files written by 11_cmip_sea_ice_extent.py. For each model:
  1. removes the forced response (the member mean, year by year), scaled by sqrt(N / (N - 1));
  2. fits the ten-year trend for windows starting 0, 1 and 2 years after the starting year;
  3. linear regression of the trend on extent in the starting year (test R², members held out);
  4. slowdown yes or no (trend more than one standard deviation above the model's mean) and its AUROC;
  5. the R² expected from year-to-year persistence alone.
Stands alone so it can run in a Kubernetes job. Needs numpy, xarray, netCDF4, s3fs, matplotlib.

  python scripts/12_cmip_sie_regressions.py --era cmip6
  python scripts/12_cmip_sie_regressions.py --era cmip6 --root cmip_local --no-upload

Output in <root>/<era>/derived/: sie_regression_<era>.md, .csv, .png
"""
import argparse
from pathlib import Path

import fsspec
import numpy as np
import xarray as xr

ENDPOINT = "https://s3-west.nrp-nautilus.io"
OFFSETS = (0, 1, 2)
FOLDS = 5
MIN_MEMBERS = 10


def storage(root, endpoint):
    if root.startswith("s3://"):
        return fsspec.filesystem("s3", client_kwargs={"endpoint_url": endpoint},
                                 config_kwargs={"s3": {"addressing_style": "path"}})
    return fsspec.filesystem("file")


def strip(root):
    return root[5:] if root.startswith("s3://") else root


def remove_forced(x, group_size=0):
    """Member anomalies about the member mean (per forcing group if given), scaled so a small ensemble keeps its full variance."""
    out = np.empty_like(x, dtype=float)
    step = group_size or x.shape[0]
    for i in range(0, x.shape[0], step):
        block = x[i:i + step]
        out[i:i + step] = (block - block.mean(axis=0, keepdims=True)) * np.sqrt(len(block) / (len(block) - 1))
    return out


def window_trends(anom, years, onsets, offset, window):
    """Slope of the anomaly over the `window` years starting `offset` years after each onset, (member, onset)."""
    t = np.arange(window) - (window - 1) / 2
    first = np.searchsorted(years, onsets) + offset
    return np.stack([anom[:, i:i + window] @ t / (t @ t) for i in first], axis=1)


def expected_r2(phi, offset, window):
    """R² between x(t) and the trend over t+offset … t+offset+window-1 for a process with lag-one correlation phi."""
    w = np.arange(window) - (window - 1) / 2
    lags = np.abs(np.subtract.outer(np.arange(window), np.arange(window)))
    return float((w @ phi ** (offset + np.arange(window))) ** 2 / (w @ phi ** lags @ w))


def auroc(score, label):
    """Area under the ROC curve from ranks. NaN when one class is absent."""
    pos, neg = score[label == 1], score[label == 0]
    if pos.size == 0 or neg.size == 0:
        return np.nan
    order = np.concatenate([pos, neg]).argsort(kind="mergesort")
    ranks = np.empty(order.size)
    ranks[order] = np.arange(1, order.size + 1)
    s = np.concatenate([pos, neg])                                         # average the ranks of ties
    for v in np.unique(s[np.isin(s, s[np.diff(np.sort(s), prepend=np.nan) == 0])]):
        ranks[s == v] = ranks[s == v].mean()
    return float((ranks[:pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def held_out(x, y, label):
    """Test R² and AUROC with whole members held out, median over folds."""
    n = x.shape[0]
    r2, auc = [], []
    for test in np.array_split(np.arange(n), min(FOLDS, n)):
        train = np.setdiff1d(np.arange(n), test)
        slope, intercept = np.polyfit(x[train].ravel(), y[train].ravel(), 1)
        resid = y[test].ravel() - (slope * x[test].ravel() + intercept)
        r2.append(1 - resid @ resid / np.sum((y[test] - y[train].mean()) ** 2))
        auc.append(auroc(np.sign(slope) * x[test].ravel(), label[test].ravel()))
    return float(np.median(r2)), float(np.nanmedian(auc)) if np.isfinite(auc).any() else np.nan


def analyse(ds, start, end, window, month):
    """All numbers for one model: a list of rows, one per start of the trend window."""
    sie = ds["sie"].sel(month=month)
    years = sie["year"].values
    start = int(ds.attrs.get("analysis_start", start))                  # a file may bring its own period
    cap = ds.attrs.get("last_window_start")
    stop = int(cap) + window + 1 if cap is not None else int(years.max())
    keep = np.isfinite(sie.sel(year=slice(start, stop)).values).all(axis=1)             # members with no gaps
    use = (years >= start) & ((years <= int(cap) + window + 1) if cap is not None else True)    # years the analysis touches
    raw = sie.values[keep][:, use]
    years = years[use]
    n = raw.shape[0]
    anom = remove_forced(raw, int(ds.attrs.get("forcing_group_size", 0)))
    phi = float(np.corrcoef(anom[:, :-1].ravel(), anom[:, 1:].ravel())[0, 1])
    rows = []
    for k in OFFSETS:
        last = min(end, years.max() - k - window + 1) if cap is None else int(cap) - k
        onsets = np.arange(start, last + 1)
        x = anom[:, np.searchsorted(years, onsets)]
        y = window_trends(anom, years, onsets, k, window)
        label = (y > y.mean() + y.std()).astype(int)
        r2_test, auc_test = held_out(x, y, label)
        r = np.corrcoef(x.ravel(), y.ravel())[0, 1]
        rows.append(dict(model=ds.attrs["model"], members=n, dropped=int((~keep).sum()), offset=k,
                         onsets=f"{onsets[0]} to {onsets[-1]}", lag1=phi, r2_all=float(r ** 2), r2_test=r2_test,
                         r2_expected=expected_r2(phi, k, window), slope_sign="-" if r < 0 else "+",
                         prevalence=float(label.mean()), auroc_test=auc_test,
                         auroc_all=auroc(np.sign(r) * x.ravel(), label.ravel()),
                         sep_mean=float(raw.mean()), trend_sd=float(y.std())))
    return rows


def write_outputs(rows, a, out):
    import csv
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"sie_regression_{a.era}"
    with open(f"{stem}.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    lines = [f"# Extent in the starting year against the {a.window}-year trend that follows, {a.era}\n",
             f"September, starting years from {a.start}. Forced response is the member mean. Test values hold out whole members "
             f"({FOLDS} folds, median). Expected R² comes from lag-one persistence alone. "
             "CESM2-LE for comparison: R² 0.276, 0.075, 0.040 and AUROC 0.77, 0.61.\n",
             "| model | members | starting years | lag-one correlation | window starts | R², all | R², test | R², expected | AUROC, test | AUROC, all | slowdown share | main figure |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['model']} | {r['members']} | {r['onsets']} | {r['lag1']:.2f} | {r['offset']} yr after | {r['r2_all']:.3f} | {r['r2_test']:.3f} | "
                     f"{r['r2_expected']:.3f} | {r['auroc_test']:.2f} | {r['auroc_all']:.2f} | {r['prevalence']:.2f} | "
                     f"{'yes' if r['members'] >= MIN_MEMBERS else 'no, under 10 members'} |")
    dropped = {r["model"]: r["dropped"] for r in rows if r["dropped"]}
    if dropped:
        lines.append("\nMembers left out for missing years: " + ", ".join(f"{m} {n}" for m, n in dropped.items()))
    Path(f"{stem}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 5))
    marks = {0: "o", 1: "s", 2: "^"}
    models = sorted({r["model"] for r in rows if r["members"] >= MIN_MEMBERS})
    colors = dict(zip(models, plt.cm.tab10(np.arange(len(models)))))
    colors.update({m: "k" for m in models if m in a.highlight})
    for r in rows:
        if r["members"] >= MIN_MEMBERS:
            big = r["model"] in a.highlight
            ax.scatter(r["r2_expected"], r["r2_all"], marker=marks[r["offset"]], color=colors[r["model"]], s=110 if big else 55,
                       edgecolor="k", linewidth=0.5, zorder=4 if big else 3)
    top = max(max(r["r2_all"], r["r2_expected"]) for r in rows) * 1.15
    ax.plot([0, top], [0, top], color="0.5", lw=1, zorder=0)
    for m in models:
        ax.scatter([], [], color=colors[m], label=m, s=55)
    for k, mk in marks.items():
        ax.scatter([], [], color="w", edgecolor="k", marker=mk, label=f"window starts {k} yr after", s=55)
    ax.set(xlim=(0, top), ylim=(0, top), xlabel="R² expected from persistence", ylabel="R² measured")
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(f"{stem}.png", dpi=200)
    return [f"{stem}.md", f"{stem}.csv", f"{stem}.png"]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--era", required=True, choices=["cmip6", "cmip7"])
    p.add_argument("--root", default="s3://arcticwatch")
    p.add_argument("--endpoint", default=ENDPOINT)
    p.add_argument("--start", type=int, default=1970, help="first starting year")
    p.add_argument("--end", type=int, default=2004, help="last starting year")
    p.add_argument("--window", type=int, default=10)
    p.add_argument("--month", type=int, default=9)
    p.add_argument("--out", default="cmip_derived")
    p.add_argument("--no-upload", action="store_true")
    p.add_argument("--extra", nargs="*", default=[], help="local extent files of other models to add, same layout (for CESM2-LE)")
    p.add_argument("--highlight", nargs="*", default=["CESM2-LE"], help="models drawn as larger black markers")
    a = p.parse_args()

    fs = storage(a.root, a.endpoint)
    derived = f"{strip(a.root)}/{a.era}/derived"
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for remote in sorted(f for f in fs.ls(derived, detail=False) if Path(f).name.startswith("sie_") and f.endswith("_historical.nc")):
        local = out / Path(remote).name
        if a.root.startswith("s3://"):
            fs.get(remote, str(local))
        else:
            local = Path(remote)
        try:
            with xr.open_dataset(local) as ds:
                rows += analyse(ds.load(), a.start, a.end, a.window, a.month)
        except Exception as e:
            print(f"FAILED {Path(remote).name}: {type(e).__name__}: {e}", flush=True)
    for extra in a.extra:
        try:
            with xr.open_dataset(extra) as ds:
                new = analyse(ds.load(), a.start, a.end, a.window, a.month)
            rows += new
        except Exception as e:
            print(f"FAILED {extra}: {type(e).__name__}: {e}", flush=True)
    for f in write_outputs(rows, a, out):
        if not a.no_upload:
            fs.put(f, f"{derived}/{Path(f).name}")


if __name__ == "__main__":
    main()
