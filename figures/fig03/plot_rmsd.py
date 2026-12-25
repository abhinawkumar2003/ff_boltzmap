#!/usr/bin/env python3
"""
Plot per-atom RMSD and bead center-of-mass deviations for Figure 3.

RMSD values are shown with 95% confidence intervals obtained
by block bootstrap resampling.

Center-of-mass deviation distributions are estimated using
Gaussian kernel density estimation with reflection at zero.

The main layout displays separate RMSD panels for the N-terminal
and C-terminal residues and a shared COM deviation panel for
each bead type.
"""
import argparse
import sys
from itertools import combinations
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.lines  # noqa: E402
import matplotlib.patches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "fig03"
DATA = OUT / "fig03_clean_data.npz"

from figures import plot_style  # noqa: E402

W = 178.0                                        # mm: two journal columns (7.0 in)
PT = 25.4 / 72                                   # mm per point
INK = "black"
# printed sizes (pt); FLOOR: the lowest each element may go if it does not fit at its target
S = dict(tick=10.0, atom=10.0, axis=11.0, bead=11.0, title=11.0, legend=11.0, letter=12.0)
FLOOR = dict(tick=9.5, atom=9.5, axis=10.5, bead=10.5, title=10.5, legend=10.0, letter=11.0)
MIN_SCRIPT_PT = 7.0             # scripts: the plain N/C subscripts, the mathtext A^-1 exponent
# tick pads: x 1.5 pt as before; y 1.8 pt (was 1.5), so that at 10 pt the ink boxes of the y "0"
# and the x "0" at a COM panel's bottom-left corner stay 0.8 mm apart (0.75 mm at 1.5 pt; the
# glyph outlines are 1.38 mm apart at 1.5 pt, so this is a conservative choice)
LW = dict(frame=1.0, tick=0.8, ticklen=2.5, tickpad=1.5, ytickpad=1.8, atompad=1.5, err=0.8,
          cap=2.0, kde=1.0, rule=0.6)
DASH = (3.0, 1.6)                                # pt on, pt off: the C-terminal KDE line
ROWS = [("BB_N", "BB_C"), ("SC1_N", "SC1_C"), ("SC2_N", "SC2_C"), ("SC3_N", "SC3_C")]
ORDER = {"BB_N": ["N", "H1", "H2", "H3", "CA", "HA", "C", "O"],
         "BB_C": ["N", "H", "CA", "HA", "C", "O", "OXT"],
         "SC1": ["CB", "HB2", "HB3", "CG", "CD1", "HD1"],
         "SC2": ["CE1", "HE1", "CZ", "HZ"], "SC3": ["CD2", "HD2", "CE2", "HE2"]}
BB_SLOTS = ["N", "H1", "H2", "H3", "H", "CA", "HA", "C", "O", "OXT"]     # grouped BB panel
BASE = {"N": "#4477AA", "C": "#009988"}          # published colors
BAR_ALPHA = 0.82                                 # published alpha, flattened onto white
BAR_W = dict(main=0.68, grouped=0.36)            # slot units; grouped: one bar of a pair
RMSD_MAX = 2.0
FIT_X = 2.0                # A: the KDE is fitted on the deviations in [0, 2] (as published)
COM_X = 1.0                # A: COM axes end (the user's chosen version)
COM_Y = 40.0
COM_XTICKS = np.round(np.arange(0, COM_X + 1e-9, 0.2), 6)
RMSD_MAJOR, COM_MAJOR = 0.5, 10.0                # labeled steps; no tick at the frame top
TITLES = {"N": "N-terminal Phe", "C": "C-terminal Phe"}
LEGEND_LABEL = dict(main={"N": "N-terminal", "C": "C-terminal"}, grouped=TITLES)
STEMS = dict(
    main="rmsd_per_atom_and_com",
    grouped="rmsd_per_atom_and_com_grouped"
)
# layout (mm). Horizontal: X0 left margin; GAP_COL from a panel's right frame to the next
# column's tick labels; GAP_YLAB from a panel's right frame to the next column's rotated label;
# YLAB_PAD between a rotated label and its tick labels; RIGHT_PAD beyond half of the last COM
# tick label. LETTER_PAD: letters start this far right of their tick-label column's left edge
# (as the current half-page layout). HEAD_SPACE: ink gap between a letter and its bead name.
X0, GAP_COL, GAP_YLAB, YLAB_PAD, RIGHT_PAD = 0.4, 2.4, 2.2, 1.1, 0.4
LETTER_PAD, HEAD_SPACE = 1.2, 1.5
# Vertical: TOP margin above the title ink; RULE_GAP below the title baseline; TITLE_GAP from the
# rule to the first headers' ink; HEAD_GAP from a header's baseline to its panel's top; H panel
# height; ROW_GAP from the atom names' ink to the next headers' ink; BOTTOM margin.
TOP, RULE_GAP, TITLE_GAP, HEAD_GAP, H, ROW_GAP, BOTTOM = 0.6, 0.8, 1.3, 1.9, 14.0, 2.2, 0.5
# legend: line samples as long as three dashes and two gaps of the dash pattern
SAMPLE = (3 * DASH[0] + 2 * DASH[1]) * PT
SAMPLE_GAP, ENTRY_GAP, SWATCH_W, SWATCH_GAP = 1.2, 3.5, 2.0, 0.9


def on_white(hex_colour, alpha):
    rgb = np.array(matplotlib.colors.to_rgb(hex_colour))
    return tuple(alpha * rgb + (1 - alpha))


def fontprops(size, weight="normal"):
    return FontProperties(family=plt.rcParams["font.family"], size=size, weight=weight)


def ink(s, size, weight="normal"):
    """Ink box (x0, y0, x1, y1) in mm of string s, origin at the start of its baseline."""
    e = TextPath((0, 0), s, prop=fontprops(size, weight)).get_extents()
    return e.x0 * PT, e.y0 * PT, e.x1 * PT, e.y1 * PT


def ink_w(s, size, weight="normal"):
    x0, _y0, x1, _y1 = ink(s, size, weight)
    return x1 - x0


def bead_tex(label):
    name, term = label.split("_")
    return name + r"$_\mathrm{" + term + "}$"


def atom_order(label, shown):
    """Indices into the cache's atom list, in chemical order (each heavy atom, then its H)."""
    shown = [str(a) for a in shown]
    want = ORDER.get(label) or ORDER[label.split("_")[0]]
    if sorted(want) != sorted(shown):
        raise SystemExit(f"{label}: chemical order {want} does not cover the atoms {shown}")
    return [shown.index(a) for a in want]


def kde_reflect(com, xk):
    """Gaussian KDE of the deviations within [0, 2] A with Scott's bandwidth (as the published
    curve), reflected at 0: f(x) = [K_h(x - x_i) + K_h(x + x_i)] / n for x >= 0.
    (Copied unchanged from make_fig03_clean.py.)"""
    from scipy.stats import gaussian_kde
    v = com[(com >= 0) & (com <= FIT_X)]
    h = float(np.sqrt(gaussian_kde(v, bw_method="scott").covariance[0, 0]))
    z1 = (xk[:, None] - v[None, :]) / h
    z2 = (xk[:, None] + v[None, :]) / h
    return (np.exp(-0.5 * z1 ** 2) + np.exp(-0.5 * z2 ** 2)).sum(1) / (len(v) * h * np.sqrt(2 * np.pi))


def load():
    z = np.load(DATA)
    data = {}
    for label in [b for r in ROWS for b in r]:
        idx = atom_order(label, z[f"{label}/shown"])
        com = z[f"{label}/com"]
        data[label] = dict(
            atoms=[str(z[f"{label}/shown"][i]) for i in idx],
            rmsd=z[f"{label}/rmsd"][idx], lo=z[f"{label}/ci_lo"][idx],
            hi=z[f"{label}/ci_hi"][idx], com=com, kde=kde_reflect(com, z["xk"]))
    return data, z["xk"], int(z["n_frames"])


class MM:
    """A figure laid out in mm from the top-left corner."""

    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W / 25.4, h / 25.4))

    def axes(self, x, y_top, w, h):
        return self.fig.add_axes([x / W, (self.h - y_top - h) / self.h, w / W, h / self.h])

    def text(self, x, y, s, **kw):              # y = baseline (or center), from the top
        return self.fig.text(x / W, 1 - y / self.h, s, **kw)

    def line(self, x0, x1, y, **kw):            # a horizontal figure-level line at y
        yy = 1 - y / self.h
        return self.fig.add_artist(matplotlib.lines.Line2D([x0 / W, x1 / W], [yy, yy], **kw))

    def rect(self, x, y_top, w, h, colour):     # a figure-level filled rectangle
        # edge color = fill color at width 0, as the bars: matplotlib then fills only. An
        # edgecolor of "none" would write a zero-alpha stroke state (/CA 0) into the PDF.
        return self.fig.add_artist(matplotlib.patches.Rectangle(
            (x / W, 1 - (y_top + h) / self.h), w / W, h / self.h, transform=self.fig.transFigure,
            facecolor=colour, edgecolor=colour, linewidth=0))


def frame(ax):
    ax.patch.set_visible(False)      # white on white; its edge-less patch is the only thing that
    for s in ax.spines.values():     # would put a zero-alpha graphics state into the PDF
        s.set_visible(True)
        s.set_linewidth(LW["frame"])
        s.set_color(INK)
        s.set_zorder(5)


def fmt(dec):
    return FuncFormatter(lambda v, _p: "0" if abs(v) < 1e-12 else f"{v:.{dec}f}")


def steps(top, major):
    """Labeled ticks every `major` below the frame top `top` (never at it)."""
    return np.round(np.arange(0, top - 1e-9, major), 6)


def yaxis(ax, maj, dec):
    ax.yaxis.set_major_locator(FixedLocator(maj))
    ax.yaxis.set_major_formatter(fmt(dec))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.tick_params(axis="y", length=LW["ticklen"], width=LW["tick"], pad=LW["ytickpad"],
                   direction="out", labelsize=S["tick"], colors=INK)


def script_size(t):
    """Printed size of a Text's mathtext sub/superscripts (None if it has none)."""
    s = t.get_text()
    if "$" not in s or not ("_" in s or "^" in s):
        return None
    from matplotlib import _mathtext
    return t.get_fontsize() * _mathtext.SHRINK_FACTOR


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


def check_type(fig):
    """(smallest text size, smallest script size); stops if a text is below its floor. Texts
    drawn here carry a role (letter, bead, sub, title, legend, axis); untagged ones are tick
    labels and atom names. Scripts: the plain subscripts and the mathtext ones (5/7 of their
    text, which Text.get_fontsize() does not see)."""
    floor = dict(letter=FLOOR["letter"], bead=FLOOR["bead"], title=FLOOR["title"],
                 legend=FLOOR["legend"], axis=FLOOR["axis"], sub=MIN_SCRIPT_PT)
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    bad, base, scripts = [], [], []
    for t in texts:
        role = getattr(t, "_fig3_role", None)
        if t.get_fontsize() < floor.get(role, min(FLOOR["tick"], FLOOR["atom"])) - 1e-9:
            bad.append((role, t.get_text(), t.get_fontsize()))
        (scripts if role == "sub" else base).append(t.get_fontsize())
        if script_size(t) is not None:
            scripts.append(script_size(t))
    bad += [("script", s) for s in scripts if s < MIN_SCRIPT_PT - 1e-9]
    if bad:
        raise SystemExit(f"below the floor: {bad}")
    return min(base), (min(scripts) if scripts else None)


def label_thickness(s, size):
    """Horizontal extent (mm) of a label rotated by 90 degrees: its layout box height."""
    f = plt.figure(figsize=(2, 2))
    t = f.text(0.5, 0.5, s, fontsize=size, rotation=90, ha="right", va="center")
    f.canvas.draw()
    bb = t.get_window_extent(f.canvas.get_renderer())
    plt.close(f)
    return bb.width / f.dpi * 25.4


def geometry(layout):
    """Every x and y position of the layout (mm)."""
    tk = (LW["ticklen"] + LW["ytickpad"]) * PT                  # y tick + pad
    tkx = (LW["ticklen"] + LW["tickpad"]) * PT                  # x tick + pad
    r_maj, c_maj = steps(RMSD_MAX, RMSD_MAJOR), steps(COM_Y, COM_MAJOR)
    rt = tk + max(ink_w(fmt(1)(v, 0), S["tick"]) for v in r_maj)     # RMSD tick-label column
    ct = tk + max(ink_w(fmt(0)(v, 0), S["tick"]) for v in c_maj)     # COM tick-label column
    ylab_r = label_thickness("RMSD (Å)", S["axis"]) + YLAB_PAD
    ylab_d = label_thickness("Density (Å$^{-1}$)", S["axis"]) + YLAB_PAD
    right = ink_w(fmt(1)(COM_X, 0), S["tick"]) / 2 + RIGHT_PAD
    # MAIN: three panels of one width; GROUPED: the RMSD panel spans MAIN's two bar columns, so
    # the COM column stands at the same place in both
    fixed = X0 + ylab_r + rt + GAP_COL + rt + GAP_YLAB + ylab_d + ct + right
    P = (W - fixed) / 3
    g = dict(tk=tk, rt=rt, ct=ct, ylab_r=ylab_r, ylab_d=ylab_d, right=right, r_maj=r_maj,
             c_maj=c_maj)
    xb1 = X0 + ylab_r + rt
    xb2 = xb1 + P + GAP_COL + rt
    xc = xb2 + P + GAP_YLAB + ylab_d + ct
    if abs(xc + P + right - W) > 1e-6:
        raise SystemExit("horizontal layout does not add up")
    if layout == "main":
        g["cols"] = [("bar", xb1, P, rt), ("bar", xb2, P, rt), ("com", xc, P, ct)]
    else:
        g["cols"] = [("bar", xb1, xb2 + P - xb1, rt), ("com", xc, P, ct)]
    g["xlab_r"] = xb1 - rt - YLAB_PAD          # right edge of the rotated RMSD label
    g["xlab_d"] = xc - ct - YLAB_PAD           # right edge of the rotated Density label
    # vertical
    head_top = ink("(a)", S["letter"], "bold")[3]             # letter ink above its baseline
    title_top = max(ink(s, S["title"])[3] for s in TITLES.values())
    atom_drop = LW["atompad"] * PT + max(ink(a, S["atom"])[3] - ink(a, S["atom"])[1]
                                         for a in BB_SLOTS + ORDER["SC1"])
    y_title = TOP + title_top
    y_rule = y_title + RULE_GAP
    y_first = y_rule + TITLE_GAP + head_top + HEAD_GAP
    pitch = H + atom_drop + ROW_GAP + head_top + HEAD_GAP
    tops = [y_first + r * pitch for r in range(len(ROWS))]
    # bottom: COM tick labels, then the x label (its ink, parentheses included, below them)
    x_lab_top = tkx + 0.926 * S["tick"] * PT + 1.5 * PT
    x_lab_ink = ink("COM deviation (Å)", S["axis"])
    tail = x_lab_top + (x_lab_ink[3] - x_lab_ink[1]) + BOTTOM
    g.update(y_title=y_title, y_rule=y_rule, tops=tops, pitch=pitch, height=tops[-1] + H + tail,
             P=P, atom_drop=atom_drop, head_top=head_top)
    return g


def bar_panel(ax, slots, series, bar_w):
    """series: [(x positions, rmsd, lo, hi, side)] on slots 0..n-1 labeled `slots`."""
    for x, h, lo, hi, side in series:
        fill = on_white(BASE[side], BAR_ALPHA)
        ax.bar(x, h, width=bar_w, color=fill, edgecolor=fill, linewidth=0,
               yerr=np.vstack([h - lo, hi - h]), capsize=LW["cap"], zorder=2,
               error_kw=dict(elinewidth=LW["err"], capthick=LW["err"], ecolor=INK, zorder=3))
    n = len(slots)
    ax.set_xlim(-0.6, n - 0.4)
    ax.set_ylim(0, RMSD_MAX)
    ax.xaxis.set_major_locator(FixedLocator(np.arange(n)))
    ax.set_xticklabels(slots, fontsize=S["atom"], color=INK)
    ax.tick_params(axis="x", length=0, pad=LW["atompad"])
    yaxis(ax, steps(RMSD_MAX, RMSD_MAJOR), 1)
    frame(ax)


def com_panel(ax, xk, kde_n, kde_c, bottom_row):
    # N solid first, C dashed on top, both as wide as the frame (1 pt): where the density is 0
    # the frame covers them exactly (a wider line leaves a colored edge along the bottom frame)
    ax.plot(xk, kde_n, color=BASE["N"], lw=LW["kde"], solid_capstyle="butt", zorder=2.0)
    ax.plot(xk, kde_c, color=BASE["C"], lw=LW["kde"], linestyle=(0, DASH), dash_capstyle="butt",
            zorder=2.1)
    ax.set_xlim(0, COM_X)
    ax.set_ylim(0, COM_Y)
    ax.xaxis.set_major_locator(FixedLocator(COM_XTICKS))
    ax.xaxis.set_major_formatter(fmt(1) if bottom_row else NullFormatter())
    ax.xaxis.set_minor_locator(NullLocator())
    yaxis(ax, steps(COM_Y, COM_MAJOR), 0)
    ax.tick_params(axis="x", which="major", length=LW["ticklen"], width=LW["tick"],
                   pad=LW["tickpad"], direction="out", labelsize=S["tick"], colors=INK)  # x: 1.5 pt
    frame(ax)
    if bottom_row:
        ax.set_xlabel("COM deviation (Å)", fontsize=S["axis"], labelpad=1.5, color=INK)
        ax.xaxis.label._fig3_role = "axis"


def bead_parts(label, size):
    """(base, subscript, subscript size, dx, dy) of a bead name such as SC3_N as mathtext lays
    out SC3$_\\mathrm{N}$: dx, dy (mm, dy > 0 downwards) from the base's origin to the
    subscript's. Read from matplotlib's own mathtext layout (the 'path' parser at 72 dpi, so in
    points), so that the plain texts drawn from it put every glyph where mathtext would."""
    from matplotlib.mathtext import MathTextParser
    r = MathTextParser("path").parse(bead_tex(label), dpi=72, prop=fontprops(size))
    base = [g for g in r.glyphs if abs(g[1] - size) < 1e-9]
    sub = [g for g in r.glyphs if g[1] < size - 1e-9]
    if not base or len(sub) != 1 or any(abs(g[4] - base[0][4]) > 1e-9 for g in base):
        raise SystemExit(f"unexpected mathtext layout of {label}: {r.glyphs}")
    return ("".join(chr(g[2]) for g in base), chr(sub[0][2]), sub[0][1],
            (sub[0][3] - base[0][3]) * PT, (base[0][4] - sub[0][4]) * PT)


def header(L, x, y, letter, name):
    """Bold letter, then the bead name in regular type, on one baseline y. A bead name with a
    subscript (SC3_N) is drawn as two plain texts, the base and a 5/7-size subscript at
    mathtext's offset: the PDF backend writes a mathtext label 0-1 pt above the baseline of the
    plain texts beside it (the rounding of its box depth; 0.99 pt for SC3_N at 11 pt), the PNG
    does not."""
    L.text(x, y, letter, fontsize=S["letter"], fontweight="bold", ha="left", va="baseline",
           color=INK)._fig3_role = "letter"
    lx1 = ink(letter, S["letter"], "bold")[2]
    if "_" in name:
        base, sub, sub_size, dx, dy = bead_parts(name, S["bead"])
    else:
        base, sub = name, None
    bx = x + lx1 + HEAD_SPACE - ink(base, S["bead"])[0]
    L.text(bx, y, base, fontsize=S["bead"], ha="left", va="baseline",
           color=INK)._fig3_role = "bead"
    if sub:
        L.text(bx + dx, y + dy, sub, fontsize=sub_size, ha="left", va="baseline",
               color=INK)._fig3_role = "sub"


def legend(L, x0, x1, y, labels, swatch):
    """One row of entries centered on [x0, x1] at baseline y: per terminus an optional bar
    swatch, a 1-pt line sample (N solid, C dashed) and its label."""
    size = S["legend"]
    cap = ink("N", size)[3]                       # cap height: samples sit at its middle
    parts = []
    for side in ("N", "C"):
        w = (SWATCH_W + SWATCH_GAP if swatch else 0) + SAMPLE + SAMPLE_GAP
        parts.append((side, w, ink(labels[side], size)))
    total = sum(w + (b[2] - b[0]) for _s, w, b in parts) + ENTRY_GAP
    x = (x0 + x1) / 2 - total / 2
    for side, w, b in parts:
        if swatch:
            L.rect(x, y - cap, SWATCH_W, cap, on_white(BASE[side], BAR_ALPHA))
            x += SWATCH_W + SWATCH_GAP
        style = dict(solid_capstyle="butt") if side == "N" else \
            dict(linestyle=(0, DASH), dash_capstyle="butt")
        L.line(x, x + SAMPLE, y - cap / 2, lw=LW["kde"], color=BASE[side], **style)
        x += SAMPLE + SAMPLE_GAP
        L.text(x - b[0], y, labels[side], fontsize=size, ha="left", va="baseline",
               color=INK)._fig3_role = "legend"
        x += (b[2] - b[0]) + ENTRY_GAP
    return total


def draw(layout="main"):
    """The figure (not saved) and a summary dict, after the layout and type checks."""
    data, xk, n_frames = load()
    beyond = {b: int((d["com"] > COM_X).sum()) for b, d in data.items()}
    top = max(float(d["hi"].max()) for d in data.values())
    if top >= RMSD_MAX:
        raise SystemExit(f"a CI ends at {top:.3f} A, above the {RMSD_MAX} A scale")
    kmax = max(float(d["kde"].max()) for d in data.values())
    if kmax >= COM_Y:
        raise SystemExit(f"a density reaches {kmax:.2f}, above the {COM_Y} scale")
    g = geometry(layout)
    L = MM(g["height"])
    letters = iter("abcdefghijklmnop")
    first_letter_x = {}
    for r, (lab_n, lab_c) in enumerate(ROWS):
        y = g["tops"][r]
        bead = lab_n.split("_")[0]
        for c, (kind, x, w, tcol) in enumerate(g["cols"]):
            ax = L.axes(x, y, w, H)
            if kind == "com":
                com_panel(ax, xk, data[lab_n]["kde"], data[lab_c]["kde"], r == len(ROWS) - 1)
                name = bead
            elif layout == "main":
                lab = (lab_n, lab_c)[c]
                d = data[lab]
                bar_panel(ax, d["atoms"], [(np.arange(len(d["atoms"])), d["rmsd"], d["lo"], d["hi"],
                                            lab[-1])], BAR_W["main"])
                name = lab
            else:
                slots = BB_SLOTS if bead == "BB" else ORDER[bead]
                series = []
                for side, lab in (("N", lab_n), ("C", lab_c)):
                    d = data[lab]
                    pos = []
                    for a in d["atoms"]:
                        k = slots.index(a)
                        other = data[lab_c if side == "N" else lab_n]["atoms"]
                        off = BAR_W["grouped"] / 2 if a in other else 0.0     # pair or single
                        pos.append(k - off if side == "N" else k + off)
                    series.append((np.array(pos), d["rmsd"], d["lo"], d["hi"], side))
                bar_panel(ax, slots, series, BAR_W["grouped"])
                name = bead
            lx = x - tcol + LETTER_PAD
            first_letter_x.setdefault(c, lx)
            header(L, lx, y - HEAD_GAP, f"({next(letters)})", name)
    # one rotated axis label per quantity, centered on the four rows
    mid = (g["tops"][0] + g["tops"][-1] + H) / 2
    for x, s in ((g["xlab_r"], "RMSD (Å)"), (g["xlab_d"], "Density (Å$^{-1}$)")):
        L.text(x, mid, s, fontsize=S["axis"], rotation=90, ha="right", va="center",
               color=INK)._fig3_role = "axis"
    # title band
    if layout == "main":
        for c, (kind, x, w, _t) in enumerate(g["cols"]):
            x0, x1 = first_letter_x[c], x + w
            if kind == "bar":          # a column title with its rule (as the current figure)
                L.text((x0 + x1) / 2, g["y_title"], TITLES["NC"[c]], fontsize=S["title"],
                       ha="center", va="baseline", color=INK)._fig3_role = "title"
                L.line(x0, x1, g["y_rule"], lw=LW["rule"], color=INK, solid_capstyle="butt")
            else:                      # the legend in the same band, without a rule
                legend(L, x0, x1, g["y_title"], LEGEND_LABEL["main"], swatch=False)
    else:
        kind, x, w, _t = g["cols"][-1]
        legend(L, first_letter_x[0], x + w, g["y_title"], LEGEND_LABEL["grouped"], swatch=True)
    smallest, script = check_type(L.fig)
    ntext = check_layout(L.fig)
    info = dict(height=g["height"], P=g["P"], cols=g["cols"], H=H, n_frames=n_frames, top=top,
                kmax=kmax, smallest=smallest, script=script, ntext=ntext, beyond=beyond,
                pitch=g["pitch"], tops=g["tops"], layout=layout)
    return L.fig, info


def style():
    plot_style.apply()
    plot_style.use_arial()
    # no path simplification: at its 1/9-pt tolerance matplotlib replaced the near-zero KDE tails
    # by chords up to 0.1 pt above the frame line, which printed as a faint edge along the frame
    plt.rcParams.update({"savefig.bbox": "standard", "savefig.pad_inches": 0.0,
                         "path.simplify": False})


def build(layout):
    fig, i = draw(layout)
    stem = STEMS[layout]
    plot_style.save(fig, str(OUT / stem))
    plt.close(fig)
    cols = ", ".join(f"{k} {w:.2f}" for k, _x, w, _t in i["cols"])
    print(f"{stem}: {W:.0f} x {i['height']:.2f} mm; panels {cols} x {i['H']:.2f} mm (row pitch "
          f"{i['pitch']:.2f}); {i['n_frames']} frames; RMSD 0-{RMSD_MAX:g} A (largest CI end "
          f"{i['top']:.3f}), COM 0-{COM_X:g} A x 0-{COM_Y:g} (largest density {i['kmax']:.2f}); "
          f"frames beyond {COM_X:g} A: " + ", ".join(f"{b} {n}" for b, n in i["beyond"].items())
          + f"; smallest type {i['smallest']:g} pt (scripts {i['script']:.2f} pt); "
          f"{i['ntext']} text boxes, none overlapping")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--layout", choices=("main", "grouped"), default="main")
    a = ap.parse_args()
    style()
    build(a.layout)


if __name__ == "__main__":
    sys.exit(main())
