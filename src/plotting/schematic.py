"""schematic.py — the experiment schematic of Fig. 1a, drawn with matplotlib (no image file needed)."""

from matplotlib.patches import FancyBboxPatch

from . import style as st

BAND, DARK_BLUE, GREY = "#f1f1ef", "#00527f", "#5f5f5f"
#: Aspect of the drawing (height / width), for sizing the panel.
ASPECT = (492 - 44) / (1020 - 20)
# letter: (title, x of the group's left edge)
GROUPS = {"A": ("Inputs, one or more", 40), "C": ("Model", 395), "B": ("Output", 750)}
INPUTS = ["SST map, JJA", "Sea ice extent", "SST indices"]
MODELS = ["CNN", "Logistic regression", "Linear regression"]
OUTPUTS = ["Slowdown, yes or no", "Trend of SIE"]
DELTA_T = ["0 yr", "1 yr", "2 yr"]
TREND_LENGTHS = ["3 yr", "5 yr", "10 yr"]
XAI = ["LRP", "Occlusion"]


def _box(ax, x, y, w, h, text="", fc="white", ec=st.INK, color=st.INK, r=10, lw=1.3, fs=12, weight="normal"):
    """Rounded box with centred text; (x, y) is the top-left corner in drawing units."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}", fc=fc, ec=ec, lw=lw))
    if text:
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", color=color, fontsize=fs, fontweight=weight)


def _arrow(ax, start, end):
    ax.annotate("", xy=end, xytext=start,
                arrowprops=dict(arrowstyle="-|>", color=st.INK, lw=1.6, shrinkA=0, shrinkB=0, mutation_scale=14))


def draw_experiment_schematic(ax, fs: float = 12):
    """What the experiments vary: (A) inputs, (B) outputs, (C) models, (D) timing, (E) explanation methods."""
    ax.set_xlim(20, 1020); ax.set_ylim(492, 44); ax.set_aspect("equal"); ax.axis("off")
    for letter, (title, x) in GROUPS.items():                              # the three grey groups and their labels
        _box(ax, x, 168, 250, 200, fc=BAND, ec="none", r=14)
        ax.text(x, 150, rf"$\mathbf{{{letter}}}$  {title}", ha="left", va="center", color=GREY, fontsize=fs)
    xa, xc, xb = (GROUPS[k][1] + 16 for k in "ACB")                        # left edge of the boxes in each group
    for i, t in enumerate(INPUTS):
        _box(ax, xa, 184 + 60 * i, 218, 48, t, fs=fs)
    for i, t in enumerate(MODELS):
        _box(ax, xc, 184 + 60 * i, 218, 48, t, fc=st.INK, color="white", fs=fs)
    for i, t in enumerate(OUTPUTS):
        _box(ax, xb, 184 + 60 * i, 218, 48, t, fs=fs)
    ax.text(xb, 307, "trend length", ha="left", va="center", color=GREY, fontsize=fs - 2)
    for i, t in enumerate(TREND_LENGTHS):
        _box(ax, xb + 76 * i, 320, 66, 36, t, r=18, fs=fs - 1)

    ax.text(xc - 12, 84, r"$\mathbf{D}$  Δt", ha="right", va="center", color=GREY, fontsize=fs)    # timing, above the model
    for i, t in enumerate(DELTA_T):
        _box(ax, xc + 76 * i, 64, 66, 40, t, ec=st.BLUE, color=DARK_BLUE, r=20, fs=fs, weight="bold")
    ax.text(xc - 12, 452, r"$\mathbf{E}$  XAI", ha="right", va="center", color=GREY, fontsize=fs)  # explanation, below
    for i, t in enumerate(XAI):
        _box(ax, xc + 114 * i, 432, 104, 40, t, r=20, fs=fs)

    _arrow(ax, (290, 268), (393, 268))                                     # inputs → model
    _arrow(ax, (645, 268), (748, 268))                                     # model → output
    _arrow(ax, (520, 104), (520, 166))                                     # timing → model
    ax.plot([875, 875], [368, 452], color=st.INK, lw=1.6, solid_capstyle="round")
    _arrow(ax, (875, 452), (631, 452))                                     # output → explanation
