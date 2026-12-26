"""
Plot the training and validation curves of the six bead-specific
normalizing flow decoders (Figure S1).

Each decoder history (data/models/june9_26/<bead>_BAT_decoder/
<bead>_BAT_history.npz) holds two arrays of 100 epochs:

    loss      mean training-batch loss over each epoch
    val_loss  loss of the held-out records at the end of each epoch

Both are the negative log-likelihood -ln q(theta | h) per record, in
nats. The saved checkpoint is the epoch with the lowest validation
loss; it is marked with an open circle.

Panels are in decoding order (BB_N, SC1_N, SC2 / SC3, BB_C, SC1_C).
The y range of each panel covers every value from epoch 2 on, and the
epoch-1 values unless one lies more than one panel range above the
rest. Only BB_C's epoch-1 training loss is left off-scale this way.

Outputs: outputs/figS01/training_curves.pdf and training_curves.png.
"""

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.legend_handler import HandlerLine2D
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter

from figures import plot_style


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

MODELS = DATA / "models" / "june9_26"

OUT = ROOT / "outputs" / "figS01"

# Decoding order
BEADS = ("BB_n", "SC1_n", "SC2", "SC3", "BB_c", "SC1_c")

TITLE = {
    "BB_n": r"BB$_{\mathrm{N}}$",
    "SC1_n": r"SC1$_{\mathrm{N}}$",
    "SC2": r"$\mathrm{SC2}$",
    "SC3": r"$\mathrm{SC3}$",
    "BB_c": r"BB$_{\mathrm{C}}$",
    "SC1_c": r"SC1$_{\mathrm{C}}$",
}

# Epoch of the lowest validation loss, as saved by training
# (checked against the checkpoints of the June 2026 models)
EXPECTED_BEST = {
    "BB_n": 86, "SC1_n": 87, "SC2": 98, "SC3": 83, "BB_c": 98, "SC1_c": 98,
}

N_EPOCHS = 100

# Style
MM = 1 / 25.4
PT = 25.4 / 72                                   # mm per point

FS = dict(tick=9.0, axis=10.0, legend=10.0, title=12.0)

LW = dict(frame=1.0, tick=0.8, ticklen=3.5, train=1.3, val=1.1,
          marker_edge=1.0)

MS = 6.0                                         # marker diameter (pt)

INK = "black"
C_TRAIN = "#08519C"                              # dark blue
C_VAL = "#E6550D"                                # orange

# Layout (mm)
W, H = 178.0, 104.0

XL, RM, CGAP = 14.5, 2.0, 10.5                   # left edge, right margin, column gap
PW = (W - XL - RM - 2 * CGAP) / 3                # panel width

BOT, RGAP, TOPM = 11.5, 3.0, 8.0                 # bottom margin, row gap, legend band
PH = (H - BOT - RGAP - TOPM) / 2                 # panel height

XLIM = (-3.0, 104.0)
XTICKS = [0, 25, 50, 75, 100]
YTICK_STEP = 5.0

MARKER_R_MM = (MS / 2 + LW["marker_edge"] / 2) * PT
BOT_MM = MARKER_R_MM + LW["ticklen"] * PT + 0.45  # lowest value clears the x ticks
TOP_MM = 1.2                                     # highest value below the top frame
LABEL_GAP_MM = 1.0                               # curves stay below the panel label

YLAB_X = XL - 10.6                               # centre of the shared y label


def set_style():
    """Matplotlib settings of the figure (Arial text and mathtext)."""

    plt.rcParams.update({
        "font.size": FS["tick"],
        "axes.linewidth": LW["frame"],
        "axes.edgecolor": INK,
        "axes.labelcolor": INK,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "xtick.top": False,
        "ytick.right": False,
        "xtick.major.size": LW["ticklen"],
        "ytick.major.size": LW["ticklen"],
        "xtick.major.width": LW["tick"],
        "ytick.major.width": LW["tick"],
        "xtick.minor.visible": False,
        "ytick.minor.visible": False,
        "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"],
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.pad": 3.0,
        "ytick.major.pad": 3.0,
        "legend.frameon": False,
        "savefig.dpi": 300,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "path.simplify": False,
        "lines.solid_joinstyle": "round",
        "lines.solid_capstyle": "butt",
    })

    plot_style.use_arial()


class RightMarker(HandlerLine2D):
    """Legend handle with its marker at the right end of the handle box."""

    def get_xdata(self, legend, xdescent, ydescent, width, height, fontsize):
        r = MS / 2 + LW["marker_edge"] / 2
        x = -xdescent + width - r
        return np.array([x, x]), np.array([x])


def load(bead):
    """Training and validation loss of one decoder."""

    path = MODELS / f"{bead}_BAT_decoder" / f"{bead}_BAT_history.npz"

    with np.load(path, allow_pickle=False) as d:
        loss = np.array(d["loss"], dtype=np.float64)
        val = np.array(d["val_loss"], dtype=np.float64)

    assert loss.shape == val.shape == (N_EPOCHS,)
    assert np.isfinite(loss).all() and np.isfinite(val).all()

    return loss, val


def y_range(loss, val):
    """Lowest and highest values to show, and the off-scale epoch-1 values."""

    later = np.r_[loss[1:], val[1:]]

    lo, hi = float(later.min()), float(later.max())

    span = hi - lo

    top, off = hi, []

    for name, v in (("training", float(loss[0])), ("validation", float(val[0]))):
        if v - hi > span:
            off.append((name, v))
        else:
            top = max(top, v)

    return lo, top, off


def limits(lo, hi, label=None):
    """y limits: lo BOT_MM above the bottom frame, hi TOP_MM below the top.

    If label = (vmax, label_bottom_mm) is given, the highest curve point
    under the panel label (vmax) is kept LABEL_GAP_MM below the label.
    """

    s = (hi - lo) / (PH - TOP_MM - BOT_MM)       # nats per mm

    if label is not None:
        vmax, lab_mm = label
        if vmax > lo:
            s = max(s, (vmax - lo) / (lab_mm - LABEL_GAP_MM - BOT_MM))

    y0 = lo - BOT_MM * s

    return y0, y0 + PH * s


def y_ticks(y0, y1):
    """Ticks every 5 nats, without ticks too close to the frame corners."""

    t = np.arange(np.ceil(y0 / YTICK_STEP), np.floor(y1 / YTICK_STEP) + 1)
    t = t * YTICK_STEP

    def mm(v):
        return (v - y0) / (y1 - y0) * PH

    return [float(v) for v in t if 2.2 <= mm(v) <= PH - 1.2]


def dense(x, y, n=40):
    """Points along a polyline."""

    t = np.linspace(0, 1, n)[:, None]

    xs = (x[:-1] + t * (x[1:] - x[:-1])).ravel()
    ys = (y[:-1] + t * (y[1:] - y[:-1])).ravel()

    return xs, ys


def panel(fig, i, bead, renderer):
    """Draw one decoder's panel."""

    loss, val = load(bead)

    ib = int(np.argmin(val))
    best = ib + 1

    assert best == EXPECTED_BEST[bead], (bead, best)

    lo, hi, off = y_range(loss, val)

    r, c = divmod(i, 3)
    x = XL + c * (PW + CGAP)
    y = BOT + (1 - r) * (PH + RGAP)

    ax = fig.add_axes([x / W, y / H, PW / W, PH / H])

    epochs = np.arange(1, N_EPOCHS + 1, dtype=np.float64)

    ax.plot(epochs, loss, color=C_TRAIN, lw=LW["train"], zorder=2)
    ax.plot(epochs, val, color=C_VAL, lw=LW["val"], zorder=3)
    ax.plot([best], [val[ib]], ls="none", marker="o", ms=MS, mfc="none",
            mec=INK, mew=LW["marker_edge"], zorder=4)

    for spine in ax.spines.values():
        spine.set_zorder(5)

    ax.set_xlim(*XLIM)
    ax.set_ylim(*limits(lo, hi))

    title = ax.text(1 - 1.6 / PW, 1 - 1.5 / PH, TITLE[bead],
                    transform=ax.transAxes, ha="right", va="top",
                    fontsize=FS["title"], color=INK, zorder=6)

    # Keep the curves below the panel label: find the highest curve point
    # in the label's x range and raise the upper y limit if needed
    px_mm = fig.dpi * MM

    bb = title.get_window_extent(renderer)

    lab_bottom_mm = (bb.y0 - ax.bbox.y0) / px_mm

    gx = LABEL_GAP_MM * px_mm * (XLIM[1] - XLIM[0]) / ax.bbox.width

    lx0 = ax.transData.inverted().transform([bb.x0, bb.y0])[0] - gx
    lx1 = ax.transData.inverted().transform([bb.x1, bb.y0])[0] + gx

    under = []

    for series in (loss, val):
        xs, ys = dense(epochs, series)
        m = (xs >= lx0) & (xs <= lx1)
        if m.any():
            under.append(ys[m].max())

    vmax = max(under) if under else lo

    y0, y1 = limits(lo, hi, (vmax, lab_bottom_mm))

    ax.set_ylim(y0, y1)

    ax.xaxis.set_major_locator(FixedLocator(XTICKS))
    ax.yaxis.set_major_locator(FixedLocator(y_ticks(y0, y1)))

    fmt = FuncFormatter(lambda t, _p: f"{t:.0f}".replace("-", "\u2212"))

    ax.xaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_formatter(fmt)

    ax.tick_params(which="both", top=False, right=False)

    if i < 3:
        ax.tick_params(axis="x", labelbottom=False)

    offs = "; ".join(f"{s} epoch 1 = {v:.4f}" for s, v in off) or "none"

    print(f"{bead:6s} best epoch {best:3d}  min val_loss {val[ib]:9.4f}  "
          f"loss there {loss[ib]:9.4f}  off-scale: {offs}")


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    set_style()

    fig = plt.figure(figsize=(W * MM, H * MM))

    renderer = fig.canvas.get_renderer()

    for i, bead in enumerate(BEADS):
        panel(fig, i, bead, renderer)

    fig.text(YLAB_X / W, (BOT + PH + RGAP / 2) / H,
             "Negative log-likelihood (nats)", rotation=90, ha="center",
             va="center", fontsize=FS["axis"], color=INK)

    fig.text((XL + 1.5 * PW + CGAP) / W, 1.2 / H, "Epoch", ha="center",
             va="bottom", fontsize=FS["axis"], color=INK)

    handles = [
        Line2D([], [], color=C_TRAIN, lw=LW["train"]),
        Line2D([], [], color=C_VAL, lw=LW["val"]),
        Line2D([], [], ls="none", marker="o", ms=MS, mfc="none", mec=INK,
               mew=LW["marker_edge"]),
    ]

    fig.legend(handles, ["Training", "Validation", "Saved checkpoint"],
               loc="upper center", ncol=3, fontsize=FS["legend"],
               bbox_to_anchor=((XL + (W - XL - RM) / 2) / W, 1 - 0.9 / H),
               handlelength=2.2, columnspacing=2.4, handletextpad=0.6,
               borderaxespad=0.0,
               handler_map={handles[2]: RightMarker(numpoints=1)})

    stem = OUT / "training_curves"

    fig.savefig(f"{stem}.pdf")
    fig.savefig(f"{stem}.png", dpi=300)

    plt.close(fig)

    print(f"\nSaved {stem}.pdf and {stem}.png")


if __name__ == "__main__":
    main()
