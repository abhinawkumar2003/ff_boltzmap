"""
Plot potential energy distributions for different levels
of configurational selection during backmapping.

Each panel compares the reference MD distribution with
one backmapping procedure before MD relaxation.

Histogram densities are normalized over the complete ensemble,
including configurations outside the displayed energy range.

Run with

    python -m figures.fig07.plot_energy_tiers

Use --selected-only to plot the actual selected configurations.
"""

import argparse
from pathlib import Path
from itertools import combinations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib import font_manager
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import FT2Font, Kerning
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FixedLocator, NullLocator

from figures import plot_style as ns


ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "outputs" / "fig07"

LO = -270.0
HI = -80.0

C_REF = "#3B6FB0"

TIERS = [
    ("No selection", "#9E9E9E"),
    ("COM penalty", "#009E73"),
    ("K = 16", "#D55E00"),
    ("K = 64", "#882255"),
]


W = 85.0


PT = 25.4 / 72


INK = "black"


S = dict(tick=8.0, axis=9.0, label=8.5, key=8.5)


LW = dict(frame=1.0, tick=0.8, ticklen=2.5, tickpad=1.5, tier=1.1, ref=0.9)


MIN_PT, MIN_SCRIPT = 7.5, 6.0


CAP = 0.716


FILL_ALPHA = 0.30


YMAX, YTICKS = 0.025, (0.0, 0.01, 0.02)


XTICKS = (-240.0, -200.0, -160.0, -120.0, -80.0)


BW = 2.5


PH, PGAP = 17.0, 2.2


LAB_PAD_X, LAB_PAD_Y = 1.6, 1.3


LAB_CLEAR = 1.0


LABELS = [[[("No selection", False)]],
          [[("COM penalty, ", False), ("M", True), (" = 200", False)]],
          [[("+ molecule-level", False)], [("selection, ", False), ("K", True), (" = 16", False)]],
          [[("+ molecule-level", False)], [("selection, ", False), ("K", True), (" = 64", False)]]]


KEY = "Reference MD"


def on_white(c, alpha):
    rgb = np.array(matplotlib.colors.to_rgb(c))
    return tuple(alpha * rgb + (1 - alpha))


def advance_mm(s, size, italic=False):
    """Pen advance of s in mm (glyph advances plus kerning): where text that follows it starts."""
    fp = FontProperties(family=plt.rcParams["font.family"], style="italic" if italic else "normal",
                        size=size)
    font = FT2Font(font_manager.findfont(fp))
    font.set_size(size, 72)
    adv, prev = 0.0, None
    for ch in s:
        gi = font.get_char_index(ord(ch))
        if prev is not None:                     # Kerning.DEFAULT: unfitted, in 1/64 pt
            adv += font.get_kerning(prev, gi, Kerning.DEFAULT) / 64.0
        adv += font.load_char(ord(ch)).linearHoriAdvance / 65536.0
        prev = gi
    return adv / 72 * 25.4


def text_mm(s, size):
    fp = FontProperties(family=plt.rcParams["font.family"], size=size)
    return TextPath((0, 0), s, prop=fp).get_extents().width / 72 * 25.4


def fmt(v, dec=0):
    return f"{v + 0.0:.{dec}f}".replace("-", "−")


class MM:
    """A figure laid out in mm from its top-left corner."""

    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W / 25.4, h / 25.4))

    def axes(self, x, y_top, w, h):
        return self.fig.add_axes([x / W, (self.h - y_top - h) / self.h, w / W, h / self.h])

    def text(self, x, y, s, **kw):              # y = baseline (or centre), from the top
        return self.fig.text(x / W, 1 - y / self.h, s, **kw)


def frame(ax):
    ax.patch.set_visible(False)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(LW["frame"])
        s.set_color(INK)
        s.set_zorder(5)


def place_label(L, ax, x_right, y_top, lines, size):
    """Right-aligned lines of plain and italic runs; returns the label's box (mm, from the top)
    as (x0, x1, y_top, y_bottom) of the ink and the Text artists."""
    pitch = 1.2 * size * PT
    arts, x0 = [], x_right
    yb = y_top + CAP * size * PT                 # first baseline: capitals touch y_top
    for k, line in enumerate(lines):
        width = sum(advance_mm(s, size, it) for s, it in line)
        x = x_right - width
        x0 = min(x0, x)
        for s, it in line:
            arts.append(L.text(x, yb + k * pitch, s, fontsize=size, ha="left", va="baseline",
                               color=INK, fontstyle="italic" if it else "normal"))
            x += advance_mm(s, size, it)
    y_bot = yb + (len(lines) - 1) * pitch + 0.21 * size * PT     # Arial descender (em)
    return (x0, x_right, y_top, y_bot), arts


def check_type(fig):
    from matplotlib import _mathtext
    sizes = []
    for t in fig.findobj(Text):
        s, txt = t.get_fontsize(), t.get_text()
        if not (t.get_visible() and txt.strip()):
            continue
        sizes.append((s, txt, "text"))
        if "$" in txt and ("^" in txt or "_" in txt):
            sizes.append((s * _mathtext.SHRINK_FACTOR, txt, "script"))
    bad = [x for x in sizes if x[0] < (MIN_PT if x[2] == "text" else MIN_SCRIPT) - 1e-9]
    if bad:
        raise SystemExit(f"type below the floor: {bad[:5]}")
    return (min(s for s, _t, k in sizes if k == "text"),
            min((s for s, _t, k in sizes if k == "script"), default=None))


def check_layout(fig):
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = fig.bbox
    boxes = []
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        bb = t.get_window_extent(rend)
        if bb.width == 0:
            continue
        boxes.append((t.get_text(), bb))
        if bb.x0 < fb.x0 - 0.5 or bb.x1 > fb.x1 + 0.5 or bb.y0 < fb.y0 - 0.5 or bb.y1 > fb.y1 + 0.5:
            raise SystemExit(f"text {t.get_text()!r} leaves the figure: {bb}")
    bad = [(a, b) for (a, ba), (b, bb) in combinations(boxes, 2) if ba.overlaps(bb)
           and min(ba.x1, bb.x1) - max(ba.x0, bb.x0) > 0.5
           and min(ba.y1, bb.y1) - max(ba.y0, bb.y0) > 0.5]
    if bad:
        raise SystemExit(f"{len(bad)} overlapping text pairs, e.g. {bad[:6]}")
    return len(boxes)


def draw(edges, reference, densities):
    """Draw the four energy distribution panels."""

    x = edges
    href = reference
    hs = densities
    kind = "hist"

    # horizontal layout (mm)
    ylab_w = 1.0 * S["axis"] * PT
    tick_out = (LW["ticklen"] + LW["tickpad"]) * PT
    ytl_w = max(text_mm(fmt(v, 2) if v else "0", S["tick"]) for v in YTICKS)
    AXL = 0.4 + ylab_w + 1.4 + ytl_w + tick_out              # left frame
    AXR = W - 0.4 - 0.5 * text_mm(fmt(XTICKS[-1]), S["tick"])  # "-80" centred on the right frame
    AW = AXR - AXL
    # vertical layout (mm)
    KEY_H = 0.5 + 1.2 * S["key"] * PT
    top0 = KEY_H + 1.6                                       # first panel top
    tops = [top0 + i * (PH + PGAP) for i in range(len(hs))]
    bot = tops[-1] + PH
    ticks_h = tick_out + 1.0 * S["tick"] * PT
    xlab_base = bot + ticks_h + 1.3 + CAP * S["axis"] * PT
    height = xlab_base + 0.25 * S["axis"] * PT + 0.9
    L = MM(height)
    print(f"  layout: {W:.0f} x {height:.1f} mm; frames x {AXL:.2f}-{AXR:.2f} mm ({AW:.1f} mm wide), "
        f"panels {PH:.1f} mm high, {PGAP:.1f} mm apart")
    to_y = lambda v_mm, top: (top + PH - v_mm) / PH * YMAX          # noqa: E731  mm -> data
    to_x = lambda x_mm: LO + (x_mm - AXL) / AW * (HI - LO)   # noqa: E731
    clear = []
    for i, ((name, colour), lines, h) in enumerate(zip(TIERS, LABELS, hs)):
        ax = L.axes(AXL, tops[i], AW, PH)
        fill = on_white(colour, FILL_ALPHA)
        ax.stairs(
            h, x, fill=True,
            color=fill, edgecolor=fill,
            lw=0, zorder=2
        )

        ax.stairs(
            h, x, color=colour,
            lw=LW["tier"], baseline=None, zorder=3
        )

        ax.stairs(
            href, x, color=C_REF,
            lw=LW["ref"], baseline=None, zorder=4
        )

        ax.set_xlim(LO, HI)
        ax.set_ylim(0, YMAX)
        ax.xaxis.set_major_locator(FixedLocator(XTICKS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator(YTICKS))
        ax.yaxis.set_minor_locator(NullLocator())
        ax.set_yticklabels([fmt(v, 2) if v else "0" for v in YTICKS])
        last = i == len(hs) - 1
        ax.set_xticklabels([fmt(v) for v in XTICKS])           # shown on the bottom panel only
        ax.tick_params(length=LW["ticklen"], width=LW["tick"], pad=LW["tickpad"], direction="out",
                       labelsize=S["tick"], colors=INK, labelbottom=last)
        frame(ax)
        # the tier label, top right; it must clear both curves wherever it spans
        box, _arts = place_label(L, ax, AXR - LAB_PAD_X, tops[i] + LAB_PAD_Y, lines, S["label"])
        x0d, x1d = to_x(box[0]), to_x(box[1])
        y_lab = to_y(box[3], tops[i])                    # data y of the label's lowest ink
        span = (x[1:] > x0d) & (x[:-1] < x1d)

        # to the lines' ink: the centre-line gap less each line's half-width (review 2026-11-14)
        gap_mm = min((y_lab - h[span].max()) / YMAX * PH - 0.5 * LW["tier"] * PT,
                     (y_lab - href[span].max()) / YMAX * PH - 0.5 * LW["ref"] * PT)
        clear.append(gap_mm)
        if gap_mm < LAB_CLEAR or box[0] < AXL + 1.0:
            raise SystemExit(f"{kind}: the label of {name!r} comes within {gap_mm:.2f} mm of a "
                             f"curve (needs {LAB_CLEAR}) or leaves its frame")
    # shared y-axis label, centred on the stack of panels
    L.text(0.4 + ylab_w / 2, (tops[0] + bot) / 2, "Density (mol kJ$^{-1}$)", fontsize=S["axis"],
           rotation=90, ha="center", va="center", color=INK)
    L.text(AXL + AW / 2, xlab_base, "Potential energy (kJ mol$^{-1}$)", fontsize=S["axis"],
           ha="center", va="baseline", color=INK)
    # key for the reference outline above the top panel, right-aligned on the frame
    yb = KEY_H - 0.25 * S["key"] * PT
    kx = AXR - advance_mm(KEY, S["key"])
    L.text(kx, yb, KEY, fontsize=S["key"], ha="left", va="baseline", color=INK)
    yc = yb - 0.5 * CAP * S["key"] * PT
    L.fig.add_artist(matplotlib.lines.Line2D([(kx - 1.6 - 6.0) / W, (kx - 1.6) / W],
                                             [1 - yc / height] * 2, transform=L.fig.transFigure,
                                             color=C_REF, lw=LW["ref"] * 1.5,
                                             solid_capstyle="butt"))
    if yb + 0.21 * S["key"] * PT > top0 - 0.8:
        raise SystemExit("the key comes within 0.8 mm of the top frame")
    smallest, script = check_type(L.fig)
    ntext = check_layout(L.fig)
    print(f"Smallest font: {smallest:g} pt")
    print(f"Text boxes: {ntext}, none overlapping")

    return L.fig, height


def style():
    ns.apply()
    ns.use_arial()
    plt.rcParams.update({"savefig.bbox": "standard", "savefig.pad_inches": 0.0,
                         "path.simplify": False})


def main():

    parser = argparse.ArgumentParser(
        description="Plot backmapped potential energy distributions."
    )

    parser.add_argument(
        "--selected-only",
        action="store_true",
        help="Plot the actual selected configurations"
    )

    args = parser.parse_args()

    suffix = "_selected" if args.selected_only else ""

    filename = OUT / f"energy_tiers{suffix}.npz"

    style()

    with np.load(filename) as data:

        edges = data["edges"]
        reference = data["reference"]

        densities = [
            data["no_selection"],
            data["com"],
            data["k16"],
            data["k64"],
        ]

        print("Selection mode:", str(data["mode"]))

    fig, height = draw(edges, reference, densities)

    stem = OUT / f"energy_distributions{suffix}"

    ns.save(fig, str(stem))

    plt.close(fig)

    print(f"Saved {stem}.pdf")
    print(f"Saved {stem}.png")


if __name__ == "__main__":
    main()
