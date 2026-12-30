#!/usr/bin/env python3
"""
15_fig2_two_panels.py — main-text Fig 2, drawn on the laptop from two small result files.

(a) R² of the ten-year trend on the starting-year value, against where the trend window starts, for
    CESM2-LE sea ice extent, global-mean temperature and white noise (docs/results_summaries/coupling/summary.md).
(b) The same R² for sea ice extent in every climate model, measured against the value expected from
    year-to-year persistence alone (cmip_derived/cmip6/sie_regression_cmip6.csv).

  python scripts/15_fig2_two_panels.py          # writes manuscript_aies/figures/fig_2.png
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
OUT = ROOT / "manuscript_aies" / "figures" / "fig_2.png"
MARKS = {0: "o", 1: "s", 2: "^"}
HIGHLIGHT = "CESM2-LE"


def coupling_table(path):
    """{series: [R² at t, t+1, t+2]} from the summary table."""
    rows = [[c.strip() for c in line.strip("|").split("|")] for line in path.read_text().splitlines() if line.startswith("| t+")]
    cols = np.array([[float(v) for v in r[1:]] for r in rows])
    return {"White noise": cols[:, 0], "Global-mean temperature": cols[:, 1], "Sea ice extent": cols[:, 2]}


def main():
    plt.rcParams.update({"font.size": 12, "axes.spines.top": False, "axes.spines.right": False})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11.5, 4.8))

    series = coupling_table(COUPLING)
    style = {"White noise": ("0.55", "--"), "Global-mean temperature": ("#D55E00", "-"), "Sea ice extent": ("#0072B2", "-")}
    for name, r2 in series.items():
        ax.plot(range(len(r2)), r2, marker="o", ms=7, lw=2, color=style[name][0], ls=style[name][1], label=name)
    ax.set_xticks(range(3))
    ax.set_xticklabels(["t", "t+1", "t+2"])
    ax.set_xlabel("first year of the trend window")
    ax.set_ylabel("R² of the ten-year trend\non the value in year t")
    ax.set_ylim(-0.01, None)
    ax.legend(frameon=False)
    ax.set_title("(a) CESM2-LE", loc="left", weight="bold")

    rows = [r for r in csv.DictReader(open(MODELS)) if int(r["members"]) >= 10]
    names = sorted({r["model"] for r in rows if r["model"] != HIGHLIGHT})
    colors = dict(zip(names, plt.cm.tab10(np.arange(len(names)))))
    colors[HIGHLIGHT] = "k"
    for r in rows:
        big = r["model"] == HIGHLIGHT
        bx.scatter(float(r["r2_expected"]), float(r["r2_all"]), marker=MARKS[int(r["offset"])], s=110 if big else 55,
                   color=colors[r["model"]], edgecolor="k", linewidth=0.5, zorder=4 if big else 3)
    top = 1.12 * max(max(float(r["r2_all"]), float(r["r2_expected"])) for r in rows)
    bx.plot([0, top], [0, top], color="0.5", lw=1, zorder=0)
    for m in ([HIGHLIGHT] if any(r["model"] == HIGHLIGHT for r in rows) else []) + names:
        bx.scatter([], [], color=colors[m], s=55, label=m)
    for k, mk in MARKS.items():
        bx.scatter([], [], color="w", edgecolor="k", marker=mk, s=55, label=f"window starts at t+{k}" if k else "window starts at t")
    bx.set(xlim=(0, top), ylim=(0, top), xlabel="R² expected from year-to-year persistence", ylabel="R² measured")
    bx.legend(frameon=False, fontsize=8, loc="upper left")
    bx.set_title("(b) sea ice extent in each climate model", loc="left", weight="bold")

    fig.tight_layout()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=300)
    print(f"saved {OUT}")


if __name__ == "__main__":
    main()
