"""Plot within-decoder BAT mutual information."""

import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.font_manager import FontProperties
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter, NullLocator

from figures import plot_style as ns
from figures.fig04.bat_utils import bat_label_variants, dof_list

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))
OUT = ROOT / "outputs/figS08"

W = ns.DOUBLE_COL / ns.MM

NAME = {
    "BB_n": r"BB$_n$", "BB_c": r"BB$_c$",
    "SC1_n": r"SC1$_n$", "SC1_c": r"SC1$_c$",
    "SC2": "SC2", "SC3": "SC3",
}

POOLED = {"SC2", "SC3"}

C = dict(
    cmap=matplotlib.colormaps["Blues"].copy(),
    gap="white",
    line="#8a8a8a",
    text="#4d4d4d",
)

C["cmap"].set_bad("#e3e3e3")
C["cmap"].set_under(C["cmap"](0.0))


PT = 25.4 / 72


INK = "black"


S = dict(lab=7.5, idx=7.5, cbt=7.5, cb=8.0, axis=8.0, corner=8.0, head=9.0, pooled=7.5,
         letter=10.0)


LW = dict(frame=1.0, tick=0.8, ticklen=2.5, tickpad=1.5, cbframe=0.8, cbticklen=2.0,
          cbtickpad=1.2, cblabpad=3.0, divider=0.5, cls_light=0.6, cls_dark=0.8)


CB_LABEL = "MI (nats)"


CBGAP, CBW = 1.8, 2.4


ROWS = [["BB_n", "BB_c"], ["SC1_n", "SC1_c"], ["SC2", "SC3"]]


LETTERS = [["a", "b"], ["c", "d"], ["e", "f"]]


CORNERS = []


HEAD = {"BB_n": ("BB", "N"), "BB_c": ("BB", "C"), "SC1_n": ("SC1", "N"), "SC1_c": ("SC1", "C")}


S_SUB, SUB_DROP = 7.5, 0.22


def bead(b):
    """Generated MI matrices in publication display order."""
    model = b + "_n" if b in POOLED else b
    bat = str(DATA / "models/june9_26" / f"{model}_bat_object.pkl")

    with np.load(OUT / "within_bead_mi.npz") as z:
        md = z[f"{b}__ref"]
        flow = z[f"{b}__tf"]

    offset = 6 if b == "BB_n" else 0
    width = len(md) + offset

    labels, _ = bat_label_variants(bat)[width]

    dl = [
        d for d in dof_list(labels, bat)
        if d["cls"] != "external"
    ]

    pos = [d["col"] - offset for d in dl]

    assert sorted(pos) == list(range(len(md)))

    return dict(
        md=md[np.ix_(pos, pos)],
        flow=flow[np.ix_(pos, pos)],
        names=[d["name"] for d in dl],
        cls=[d["cls"] for d in dl],
        n=len(dl),
        max=float(max(np.nanmax(md), np.nanmax(flow))),
    )


def scales(D, scale, discrete):
    """Continuous color scale independently for each decoder."""
    for d in D.values():
        vmax = np.ceil(d["max"] / 0.01 - 1e-9) * 0.01

        d["sc"] = dict(
            norm=matplotlib.colors.Normalize(0.0, vmax),
            vmax=vmax,
            step=None,
        )


def text_mm(s, size):
    fp = FontProperties(family=plt.rcParams["font.family"], size=size)
    return TextPath((0, 0), s, prop=fp).get_extents().width / 72 * 25.4


class MM:
    """Figure laid out in millimetres from the top-left corner."""

    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(ns.DOUBLE_COL, h * ns.MM))

    def axes(self, x, y_top, w, h):
        return self.fig.add_axes([x / W, (self.h - y_top - h) / self.h, w / W, h / self.h])

    def text(self, x, y, s, **kw):              # y = baseline, from the top
        return self.fig.text(x / W, 1 - y / self.h, s, **kw)


def plain(b):
    return NAME[b].replace("$_n$", "n").replace("$_c$", "c")


def advance_mm(s, size):
    """Pen advance of s in mm (glyph advances plus kerning), as make_fig04_clean.advance_mm."""
    from matplotlib import font_manager
    from matplotlib.font_manager import FontProperties
    from matplotlib.ft2font import FT2Font, Kerning
    font = FT2Font(font_manager.findfont(FontProperties(family=plt.rcParams["font.family"],
                                                        size=size)))
    font.set_size(size, 72)
    adv, prev = 0.0, None
    for ch in s:
        gi = font.get_char_index(ord(ch))
        if prev is not None:
            adv += font.get_kerning(prev, gi, Kerning.DEFAULT) / 64.0
        adv += font.load_char(ord(ch)).linearHoriAdvance / 65536.0
        prev = gi
    return adv * PT


def tick_mm():
    return (LW["ticklen"] + LW["tickpad"]) * PT


def cb_room():
    """Width (mm) to the right of a map taken by its colour bar, tick labels and label."""
    return (CBGAP + CBW + (LW["cbticklen"] + LW["cbtickpad"]) * PT + text_mm("0.00", S["cbt"])
            + LW["cblabpad"] * PT + S["cb"] * PT + 0.3)


def bar_ticks(sc, h_mm):
    """3-6 ticks from 0 on bin edges (or round values), preferring a set that ends at the top of
    the scale, at least 1.8 label heights apart."""
    vmax, bw = sc["vmax"], sc["step"]
    steps = [bw * m for m in (1, 2, 4, 5, 10)] if bw else [0.02, 0.05, 0.1, 0.2]
    best = None
    for st in steps:
        k = vmax / st
        nl = int(np.floor(k + 1e-9)) + 1
        end = abs(k - round(k)) < 1e-6
        if 3 <= nl <= 6 and h_mm * st / vmax >= 1.8 * S["cbt"] * PT:
            key = (0 if end else 1, abs(nl - 5))
            if best is None or key < best[0]:
                best = (key, st, nl)
    if best is None:
        raise SystemExit(f"no colour-bar ticks fit: vmax {vmax}, bar {h_mm:.1f} mm")
    _, st, nl = best
    t = np.round(np.arange(nl) * st, 6)
    dec = next(d for d in (1, 2, 3) if np.all(np.abs(np.round(t, d) - t) < 1e-9))
    return t, dec


def vbar(L, x, y_top, h, sc):
    """Vertical, fully vector colour bar, as tall as its map; ticks and label on the right."""
    cax = L.axes(x, y_top, CBW, h)
    sm = matplotlib.cm.ScalarMappable(norm=sc["norm"], cmap=C["cmap"])
    cb = L.fig.colorbar(sm, cax=cax, orientation="vertical", drawedges=sc["step"] is not None)
    cb.solids.set_rasterized(False)
    if sc["step"] is not None:                   # thin white lines between the colour bins
        cb.dividers.set_color("white")
        cb.dividers.set_linewidth(LW["divider"])
    t, dec = bar_ticks(sc, h)
    cb.set_ticks(t)
    cb.ax.yaxis.set_minor_locator(NullLocator())
    cb.ax.yaxis.set_major_formatter(FuncFormatter(
        lambda v, _p: "0" if abs(v) < 1e-12 else f"{v:.{dec}f}"))
    cb.ax.tick_params(labelsize=S["cbt"], length=LW["cbticklen"], width=LW["tick"],
                      pad=LW["cbtickpad"], colors=INK)
    cb.outline.set_linewidth(LW["cbframe"])
    cb.outline.set_edgecolor(INK)
    cb.set_label(CB_LABEL, fontsize=S["cb"], labelpad=LW["cblabpad"], color=INK)
    return cb


def draw(ax, M, cls, sc, names=None, xlabels=True, ylabels=True):
    """One MI map: cells edge to edge (white hairlines on Blues), class boundaries, black frame;
    ticks named (names) or numbered 1, 5, 10, ... (names=None)."""
    n = len(M)
    dark = C["gap"] != "white"
    ax.pcolormesh(np.arange(n + 1), np.arange(n + 1), np.ma.masked_invalid(M), cmap=C["cmap"],
                  norm=sc["norm"], edgecolors=C["gap"], linewidth=0.3, rasterized=False)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    for k in range(1, n):                        # bonds | angles | torsions
        if cls[k] != cls[k - 1]:
            for f in (ax.axhline, ax.axvline):
                f(k, color=C["line"], lw=LW["cls_dark"] if dark else LW["cls_light"], zorder=3)
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(LW["frame"])
        s.set_color(INK)
        s.set_zorder(4)
    ax.tick_params(length=LW["ticklen"], width=LW["tick"], pad=LW["tickpad"], colors=INK,
                   direction="out")
    if names is not None:
        pos = np.arange(n) + 0.5
        ax.set_xticks(pos)
        ax.set_yticks(pos)
        ax.set_xticklabels(names if xlabels else [], rotation=90, fontsize=S["lab"])
        ax.set_yticklabels(names if ylabels else [], fontsize=S["lab"])
    else:
        t = [0] + list(range(4, n, 5))
        ax.set_xticks(np.array(t) + 0.5)
        ax.set_yticks(np.array(t) + 0.5)
        ax.set_xticklabels([str(i + 1) for i in t] if xlabels else [], fontsize=S["idx"])
        ax.set_yticklabels([str(i + 1) for i in t] if ylabels else [], fontsize=S["idx"])


def corner(ax, M, s, where):
    """Bold label in an empty corner of a map: 'tr' top right, 'bl' bottom left."""
    n = len(M)
    kw = dict(fontsize=S["corner"], fontweight="bold", color=C["text"] if C["gap"] != "white"
              else INK, zorder=6)
    if where == "tr":
        t = ax.text(n - 0.35, 0.3, s, ha="right", va="top", **kw)
    else:
        t = ax.text(0.35, n - 0.3, s, ha="left", va="bottom", **kw)
    CORNERS.append((ax, t, M))


def header(L, x_letter, x_center, y, letter, b):
    """'(a)' at the block's left edge; the decoder name centred over its map(s)."""
    L.text(x_letter, y, f"({letter})", fontsize=S["letter"], fontweight="bold", ha="left",
           va="baseline", color=INK)
    w_name = text_mm(plain(b), S["head"])
    if b in POOLED:
        q = "(both residues)"
        tot = w_name + 1.2 + text_mm(q, S["pooled"])
        x0 = x_center - tot / 2
        L.text(x0, y, NAME[b], fontsize=S["head"], ha="left", va="baseline", color=INK)
        L.text(x0 + w_name + 1.2, y, q, fontsize=S["pooled"], ha="left", va="baseline",
               color=INK)
    else:                                        # "BB" + subscript "N", centred on the pen advance
        name, sub = HEAD[b]
        parts = [(name, S["head"], 0.0), (sub, S_SUB, SUB_DROP * S["head"] * PT)]
        x = x_center - sum(advance_mm(t, sz) for t, sz, _d in parts) / 2
        for t, sz, drop in parts:
            L.text(x, y + drop, t, fontsize=sz, ha="left", va="baseline", color=INK,
                   gid=f"title:{b}")
            x += advance_mm(t, sz)


def split_layout(out, discrete):
    D = {b: bead(b) for r in ROWS for b in r}
    scales(D, "bead", discrete)
    for d in D.values():                         # MD above the diagonal, flow below it
        i, j = np.indices((d["n"], d["n"]))
        d["map"] = np.where(j > i, d["md"], d["flow"])
        d["map"][i == j] = np.nan
    lab_w = {b: max(text_mm(s, S["lab"]) for s in D[b]["names"]) for b in D}
    X0, RIGHT, TOP, HEAD, GAPX, GAPY, BOTTOM = 0.3, 0.3, 0.3, 6.2, 5.0, 5.0, 0.6
    tk, cbr = tick_mm(), cb_room()
    ncol = [max(D[r[k]]["n"] for r in ROWS) for k in range(2)]
    ylab = [max(lab_w[r[k]] for r in ROWS) + tk + 0.2 for k in range(2)]
    cell = (W - X0 - RIGHT - sum(ylab) - 2 * cbr - GAPX) / sum(ncol)
    xs = [X0 + ylab[0]]
    xs.append(xs[0] + ncol[0] * cell + cbr + GAPX + ylab[1])
    rh = [max(D[b]["n"] * cell + tk + lab_w[b] for b in r) for r in ROWS]
    y_tops, y = [], TOP
    for h in rh:
        y += HEAD
        y_tops.append(y)
        y += h + GAPY
    L = MM(y - GAPY + BOTTOM)
    for r, row in enumerate(ROWS):
        for k, b in enumerate(row):
            d = D[b]
            side = d["n"] * cell
            ax = L.axes(xs[k], y_tops[r], side, side)
            draw(ax, d["map"], d["cls"], d["sc"], names=d["names"])
            corner(ax, d["map"], "MD", "tr")
            corner(ax, d["map"], "Flow", "bl")
            vbar(L, xs[k] + side + CBGAP, y_tops[r], side, d["sc"])
            header(L, xs[k] - ylab[k], xs[k] + side / 2, y_tops[r] - 2.3, LETTERS[r][k], b)
    finish(L, out, D, f"split layout: cell {cell:.2f} mm ({cell / PT:.1f} pt; DOF names "
                      f"{S['lab']} pt), figure {W:.0f} x {L.h:.1f} mm")


def finish(L, out, D, msg):
    ns.save(L.fig, str(OUT / out))
    plt.close(L.fig)

    print(msg)

    for b, d in D.items():
        print(f"{b}: color scale 0–{d['sc']['vmax']:.2f} nats")

    print("Saved", OUT / f"{out}.pdf")


def main():
    ns.apply()
    ns.use_arial()

    plt.rcParams.update({
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
    })

    split_layout("within_bead_mi", False)


if __name__ == "__main__":
    main()
