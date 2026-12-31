#!/usr/bin/env python3
"""
15_fig2_two_panels.py — main-text Fig 2 (three panels), drawn on the laptop from two small result files.

(a) Illustration with one white-noise series: the trend fitted from year t contains the value in year t,
    the trend fitted from year t+1 does not.
(b) Test R² of the ten-year trend on the value in year t, against the first year of the trend window, for
    white noise (exact value), and for global-mean temperature and September sea ice extent in CESM2-LE.
(c) The same R² for sea ice extent in CESM2-LE and each CMIP model, against the value expected from
    year-to-year persistence alone.
The two slowdown predictors on the two trend windows are panel (a) of Fig 3 (13_paper_figures.py composites).

Inputs: docs/results_summaries/coupling/summary.md and cmip_derived/cmip6/sie_regression_cmip6.csv.

  python scripts/15_fig2_two_panels.py          # writes manuscript_aies/figures/Fig_2.png
"""
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
COUPLING = ROOT / "docs" / "results_summaries" / "coupling" / "summary.md"
MODELS = ROOT / "cmip_derived" / "cmip6" / "sie_regression_cmip6.csv"
OUT = ROOT / "manuscript_aies" / "figures" / "Fig_2.png"
MARKS = {0: "o", 1: "s", 2: "^"}
CESM = "CESM2-LE"
CMIP7 = {"UKCM2-0-LL", "UKESM1-3-LL", "CanESM5-1", "CanESM6-0-MR", "MRI-ESM3-4", "FGOALS-g3-5", "IPSL-CM7A", "CAS-ESM2-1-CSM", "ICON-XPP-1-1"}
ORANGE, BLUE = "#D55E00", "#0072B2"


def coupling_table(path):
    """White noise and global-mean temperature R² at t, t+1, t+2 from the summary table."""
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in path.read_text().splitlines() if line.startswith("| t+")]
    cols = np.array([[float(v) for v in r[1:]] for r in rows])
    return cols[:, 0], cols[:, 1]


def example_series():
    """Eleven years of white noise with a high first value, and the two fitted trend lines."""
    x = np.array([2.1, -0.3, 0.6, -0.8, 0.2, 0.9, -0.5, 0.1, -0.9, 0.4, 0.7])
    years = np.arange(11)
    fit = lambda sl: np.polyval(np.polyfit(years[sl], x[sl], 1), years[sl])
    return years, x, fit(slice(0, 10)), fit(slice(1, 11))


def main():
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(12.5, 9.6))
    gs = fig.add_gridspec(2, 2)
    ax, bx, cx = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, 0])

    years, x, line0, line1 = example_series()
    ax.plot(years, x, color="0.6", lw=1, zorder=1)
    ax.scatter(years[1:], x[1:], s=38, color="0.35", zorder=3)
    ax.scatter(years[0], x[0], s=150, color="k", zorder=4, label="value in year t (the predictor)")
    ax.plot(years[:10], line0, color=ORANGE, lw=2.6, label="trend over t to t+9")
    ax.plot(years[1:], line1, color=BLUE, lw=2.6, label="trend over t+1 to t+10")
    ax.set_xticks([0, 1, 5, 9, 10])
    ax.set_xticklabels(["t", "t+1", "t+5", "t+9", "t+10"])
    ax.set_yticks([])
    ax.set_ylabel("anomaly")
    ax.legend(frameon=False, fontsize=10, loc="upper right")
    ax.set_title("(a)", loc="left", weight="bold")

    noise, gmt = coupling_table(COUPLING)
    rows = [r for r in csv.DictReader(open(MODELS)) if int(r["members"]) >= 10]
    names = sorted({r["model"] for r in rows if r["model"] != CESM})
    colors = dict(zip(names, plt.cm.tab10(np.arange(len(names)))))
    colors[CESM] = "k"
    series = {m: [float(r["r2_test"]) for r in sorted((r for r in rows if r["model"] == m), key=lambda r: int(r["offset"]))] for m in [CESM] + names}
    if series[CESM]:
        bx.plot(range(3), series[CESM], marker="o", ms=7, lw=2.6, color="k", label=f"sea ice extent, {CESM}", zorder=5)
    bx.plot(range(3), gmt, marker="o", ms=6, lw=2, color=ORANGE, label=f"global-mean temperature, {CESM}", zorder=4)
    bx.plot(range(3), noise, marker="o", ms=6, lw=2, color="0.45", ls=":", label="white noise (exact)", zorder=4)
    bx.set_xticks(range(3))
    bx.set_xticklabels(["t", "t+1", "t+2"])
    bx.set_xlabel("first year of the ten-year trend window")
    bx.set_ylabel("R² of the trend on the value in year t\n(test members)")
    bx.set_ylim(-0.01, None)
    bx.legend(frameon=False, fontsize=10)
    bx.set_title("(b)", loc="left", weight="bold")

    for r in rows:
        big = r["model"] == CESM
        cx.scatter(float(r["r2_expected"]), float(r["r2_test"]), marker=MARKS[int(r["offset"])], s=110 if big else 55,
                   color=colors[r["model"]], edgecolor="k", linewidth=0.5, zorder=4 if big else 3)
    top = 1.1 * max(max(float(r["r2_test"]), float(r["r2_expected"])) for r in rows)
    cx.plot([0, top], [0, top], color="0.5", lw=1, zorder=0)
    for m in [CESM] + names:
        if series[m]:
            era = "" if m == CESM else " (CMIP7)" if m in CMIP7 else " (CMIP6)"
            cx.scatter([], [], color=colors[m], s=55, label=m + era)
    for k, mk in MARKS.items():
        cx.scatter([], [], color="w", edgecolor="k", marker=mk, s=55, label="window starts at t" + (f"+{k}" if k else ""))
    cx.set(xlim=(0, top), ylim=(-0.01, top), xlabel="R² expected from year-to-year persistence of SIE", ylabel="R² measured (test members)")
    cx.legend(frameon=False, fontsize=11, loc="upper left", bbox_to_anchor=(1.08, 1.0))      # in the empty quarter to the right
    cx.set_title("(c)", loc="left", weight="bold")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
