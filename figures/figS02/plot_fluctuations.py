"""
Compare intrinsic atomic fluctuations with teacher-forced
backmapping errors for diphenylalanine.

Restrained molecular dynamics simulations provide an estimate
of the intrinsic fluctuations at fixed coarse-grained coordinates.

Circles indicate medians, thick bars indicate interquartile ranges,
and thin lines indicate the 5th and 95th percentiles.

Equivalent atoms are indicated by asterisks. Their intrinsic
fluctuations include symmetry-equivalent atom assignments.

Run with

    python -m figures.figS02.plot_fluctuations
"""

from __future__ import annotations

import contextlib
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib import _mathtext, font_manager, ticker
from matplotlib.colors import to_hex, to_rgba
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import FT2Font, Kerning
from matplotlib.lines import Line2D
from matplotlib.markers import TICKRIGHT
from matplotlib.patches import Patch, Rectangle
from matplotlib.textpath import TextPath

from figures import plot_style as ns


ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "outputs" / "figS02"
DATA = OUT / "fig_10k_data.npz"


C_MD = "#8A8A8A"


C_RES = {"n": "#4477AA", "c": "#009988"}


ORDER = {"BB_n": ["N", "H1", "H2", "H3", "CA", "HA", "C", "O"],
         "BB_c": ["N", "H", "CA", "HA", "C", "O", "OXT"],
         "SC1": ["CB", "HB2", "HB3", "CG", "CD1", "HD1"],
         "SC2": ["CE1", "HE1", "CZ", "HZ"],
         "SC3": ["CD2", "HD2", "CE2", "HE2"]}


TYPES = ("BB", "SC1", "SC2", "SC3")


PCT = [5, 25, 50, 75, 95]


OFF = 0.19


WIDTHS = dict(zip(TYPES, [8, 6, 4, 4]))


YMAX, YSTEP = 2.4, 0.5


COM_YLIM, COM_XLIM = (3e-3, 1.0), (-0.6, 3.6)


BAND_Y0 = 1e-4


BAND_ALPHA = 0.25


LEGEND = ["Ideal decoder (restrained MD at fixed CG)", "Decoder, N-terminal", "Decoder, C-terminal",
          "Ideal decoder COM = 0 (restraint-limited MD)"]


HEADERS = {"n": "N-terminal Phe", "c": "C-terminal Phe"}


YLAB, YLAB_COM, COM_TITLE = "Atomic deviation (Å)", "COM deviation (Å)", "Bead COM"


W = 178.0


PT = 25.4 / 72


DPI = 600


K_MM = 25.4 / DPI


INK = "black"


FS = dict(tick=9.0, axis=10.0, title=10.0, sub=7.5, head=10.0, legend=10.0)


SUB_DROP = 0.22


LW = dict(frame=1.0, tick=0.8, ticklen=3.5, minor=0.6, minorlen=2.0, tickpad=3.0, labelpad=3.0)


MK = dict(thin=0.8, thick=2.5, ms=3.6, mew=0.85)


MIN_PT = 6.0


LEG_KW = dict(fontsize=FS["legend"], handlelength=1.6, handletextpad=0.6, columnspacing=2.0, labelspacing=0.45,
              borderaxespad=0.0, borderpad=0.0, frameon=False)


LEG_2X2 = ("ideal", "band", "n", "c")


LEG_ROW = ("ideal", "n", "c", "band")


MARG = dict(l=0.3, r=0.5, t=0.3, b=0.3)


GAP = dict(bead=2.5, com=2.5, col=5.0, legend=2.5, row=3.5, row_d=3.0)


TITLE_BASE = 2.4


HEAD_PITCH = 4.6


PH = dict(clean=36.0, transposed=32.0)


U_COM = 4


def setup_style():
    plt.rcParams.update({
        "font.size": FS["tick"],
        "axes.linewidth": LW["frame"], "axes.edgecolor": INK, "axes.labelcolor": INK,
        "axes.spines.left": True, "axes.spines.bottom": True, "axes.spines.top": True, "axes.spines.right": True,
        "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
        "xtick.major.size": LW["ticklen"], "ytick.major.size": LW["ticklen"],
        "xtick.major.width": LW["tick"], "ytick.major.width": LW["tick"],
        "ytick.minor.size": LW["minorlen"], "ytick.minor.width": LW["minor"],
        "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "xtick.color": INK, "ytick.color": INK,
        "xtick.major.pad": LW["tickpad"], "ytick.major.pad": LW["tickpad"], "ytick.minor.pad": LW["tickpad"],
        "legend.frameon": False, "savefig.dpi": DPI, "savefig.bbox": "standard", "pdf.fonttype": 42,
        "ps.fonttype": 42, "path.simplify": False, "mathtext.default": "regular",
    })
    ns.use_arial()


def _fp(size, weight="normal"):
    return FontProperties(family=plt.rcParams["font.family"], size=size, weight=weight)


def advance_mm(s, size, weight="normal"):
    """Pen advance of s in mm: glyph advances plus kerning, as the PDF backend lays text out (Kerning.UNFITTED)."""
    font = FT2Font(font_manager.findfont(_fp(size, weight)))
    font.set_size(size, 72)
    adv, prev = 0.0, None
    for ch in s:
        gi = font.get_char_index(ord(ch))
        if prev is not None:
            adv += font.get_kerning(prev, gi, Kerning.UNFITTED) / 64.0
        adv += font.load_char(ord(ch)).linearHoriAdvance / 65536.0
        prev = gi
    return adv * PT


def ink_mm(s, size, weight="normal"):
    """(x0, y0, x1, y1) of the outline ink of s in mm, relative to its pen origin on the baseline (y up)."""
    e = TextPath((0, 0), s, prop=_fp(size, weight)).get_extents()
    return e.x0 * PT, e.y0 * PT, e.x1 * PT, e.y1 * PT


def box_mm(fig, s, size, weight="normal", rotation=0.0):
    """matplotlib layout box (width, height) of a text in mm."""
    t = fig.text(0, 0, s, fontsize=size, fontweight=weight, rotation=rotation)
    bb = t.get_window_extent(fig.canvas.get_renderer())
    t.remove()
    return bb.width * K_MM, bb.height * K_MM


def panel_labels(D):
    """Category labels per panel, in plot_all.py's order, '*' on equivalent atoms."""
    out = {}
    for term in "nc":
        for t in TYPES:
            b = f"{t}_{term}"
            if f"{b}__names" not in D.files:
                raise SystemExit(f"{b} is not in the npz")
            names = list(D[f"{b}__names"])
            eq = set(int(i) for i in D[f"{b}__eq"])
            out[b] = [a + ("*" if names.index(a) in eq else "") for a in ORDER.get(b, ORDER.get(t))]
        out[f"COM_{term}"] = list(TYPES)
    return out


def interval(ax, x, v, color, rec, key, who):
    """plot_all.interval(): thin 5-95 % line, thick IQR bar, white median circle (sizes scaled to the type)."""
    lo, q1, med, q3, hi = np.percentile(np.ravel(v), PCT)
    ax.plot([x, x], [lo, hi], color=color, lw=MK["thin"], solid_capstyle="butt", zorder=2)
    ax.plot([x, x], [q1, q3], color=color, lw=MK["thick"], solid_capstyle="butt", zorder=3)
    ax.plot(x, med, "o", ms=MK["ms"], mfc="white", mec=color, mew=MK["mew"], zorder=4)
    rec.append(dict(key=key, who=who, x=float(x), lo=lo, q1=q1, med=med, q3=q3, hi=hi, color=color))


def draw_bead(ax, D, t, term, rec):
    b = f"{t}_{term}"
    names = list(D[f"{b}__names"])
    eq = set(int(i) for i in D[f"{b}__eq"])
    order = ORDER.get(b, ORDER.get(t))
    for x, a in enumerate(order):
        j = names.index(a)
        if j in eq:                                   # kind raw, equivalent atom: MD pooled over relabellings
            m, d = D[f"{b}__md_rs"][..., j], D[f"{b}__dec_raw"][:, j]
        else:
            m, d = D[f"{b}__md_sym"][..., j], D[f"{b}__dec_raw"][:, j]
        interval(ax, x - OFF, m, C_MD, rec, b, "ideal")
        interval(ax, x + OFF, d, C_RES[term], rec, b, "decoder")
    ax.set_xlim(-0.6, len(order) - 0.4 if t != "BB" else 7.6)


def band_top(D):
    return max(np.percentile(D[k], 95) for k in D.files if k.endswith("__com_md"))


def draw_com(ax, D, term, rec):
    for x, t in enumerate(TYPES):
        b = f"{t}_{term}"
        interval(ax, x, D[f"{b}__com_dec"], C_RES[term], rec, f"COM_{term}", "decoder")
    md_p95 = band_top(D)
    ax.axhspan(BAND_Y0, md_p95, color=C_MD, alpha=BAND_ALPHA, lw=0, zorder=1)
    ax.set_yscale("log")
    ax.set_ylim(*COM_YLIM)
    ax.set_xlim(*COM_XLIM)
    return md_p95


def add_legend(fig, H, ncol=2, order=LEG_2X2):
    def glyph(c):        # as plot_all.py's handles (a thick bar with the white median circle), scaled like the marks
        return Line2D([], [], color=c, lw=MK["thick"], marker="o", ms=MK["ms"], mfc="white", mec=c, mew=MK["mew"])
    h = {"ideal": glyph(C_MD), "n": glyph(C_RES["n"]), "c": glyph(C_RES["c"]),
         "band": Patch(color=C_MD, alpha=BAND_ALPHA, lw=0)}
    lab = {"ideal": LEGEND[0], "n": LEGEND[1], "c": LEGEND[2], "band": LEGEND[3]}
    return fig.legend([h[k] for k in order], [lab[k] for k in order], loc="upper center", ncol=ncol,
                      bbox_to_anchor=(0.5, 1 - MARG["t"] / H), **LEG_KW)


def measure(fig):
    m = dict(tickpad=LW["tickpad"] * PT, labpad=LW["labelpad"] * PT)
    m["tw_bead"] = max(box_mm(fig, s, FS["tick"])[0] for s in ("0.0", "0.5", "1.0", "1.5", "2.0"))
    m["tw_com"] = max(box_mm(fig, s, FS["tick"])[0]
                      for s in (r"$\mathdefault{10^{-2}}$", r"$\mathdefault{10^{-1}}$", r"$\mathdefault{10^{0}}$"))
    m["ylab"] = max(box_mm(fig, s, FS["axis"], rotation=90)[0] for s in (YLAB, YLAB_COM))
    m["cap_head"] = ink_mm("N", FS["head"], "bold")[3]
    m["cap_title"] = ink_mm("B", FS["title"])[3]
    m["cap_tick"] = ink_mm("H", FS["tick"])[3]
    ren = fig.canvas.get_renderer()
    m["desc_tick"] = ren.get_text_width_height_descent("lp", _fp(FS["tick"]), ismath=False)[2] * K_MM
    hp = fig.get_size_inches()[1] * 25.4
    for key, ncol, order in (("legend", 2, LEG_2X2), ("legend_row", 4, LEG_ROW)):
        leg = add_legend(fig, hp, ncol, order)
        bb = leg.get_window_extent(ren)
        m[f"{key}_w"], m[f"{key}_h"] = bb.width * K_MM, bb.height * K_MM
        leg.remove()
    return m


def layout_clean(m, labels):
    rb = m["ylab"] + m["labpad"] + m["tw_bead"] + m["tickpad"]     # y label + tick labels left of BB
    rc = m["ylab"] + m["labpad"] + m["tw_com"] + m["tickpad"]      # ... left of the COM panel
    x_bb = MARG["l"] + rb
    units = [WIDTHS[t] for t in TYPES]
    u = (W - MARG["r"] - x_bb - 3 * GAP["bead"] - GAP["com"] - rc) / (sum(units) + U_COM)
    xw, x = {}, x_bb
    for t, n in zip(TYPES, units):
        xw[t] = (x, n * u)
        x += n * u + GAP["bead"]
    xw["COM"] = (xw["SC3"][0] + xw["SC3"][1] + GAP["com"] + rc, U_COM * u)
    panels, heads, ylabs = [], [], []
    y = MARG["t"] + m["legend_h"] + GAP["legend"]
    for term in "nc":
        head_base = y + m["cap_head"]
        title_base = head_base + HEAD_PITCH
        top = title_base + TITLE_BASE
        bot = top + PH["clean"]
        name_end = bot + m["tickpad"]
        keys = [f"{t}_{term}" for t in TYPES] + [f"COM_{term}"]
        longest = max(advance_mm(s, FS["tick"]) for k in keys for s in labels[k])
        for t in TYPES + ("COM",):
            x0, w = xw[t]
            key = f"{t}_{term}" if t != "COM" else f"COM_{term}"
            panels.append(dict(key=key, kind="com" if t == "COM" else "bead", t=t, term=term, x0=x0, top=top,
                               w=w, h=PH["clean"], ylabels=t in ("BB", "COM"),
                               title=(COM_TITLE, None) if t == "COM" else (t, term.upper()),
                               title_base=title_base, names="rot", name_end=name_end))
        heads.append(dict(text=HEADERS[term], x=MARG["l"], base=head_base, align="left", term=term))
        ylabs.append(dict(text=YLAB, x_right=x_bb - m["tickpad"] - m["tw_bead"] - m["labpad"], yc=(top + bot) / 2,
                          key=f"BB_{term}"))
        ylabs.append(dict(text=YLAB_COM, x_right=xw["COM"][0] - m["tickpad"] - m["tw_com"] - m["labpad"],
                          yc=(top + bot) / 2, key=f"COM_{term}"))
        y = name_end + longest + GAP["row"]
    H = y - GAP["row"] + MARG["b"]
    return dict(panels=panels, heads=heads, ylabs=ylabs, H=H, unit=u)


def ftext(fig, H, x, y, s, **kw):
    """Text at (x, y) mm from the top-left; ha='left', va='baseline' puts the pen origin exactly there."""
    return fig.text(x / W, (H - y) / H, s, color=INK, **kw)


def style_axes(ax):
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(LW["frame"])
        sp.set_color(INK)
        sp.set_zorder(5)                     # frames above the data (glyphs 2-4, band 1)
    ax.xaxis.set_zorder(4.5)                 # ticks above the band, below the frames
    ax.yaxis.set_zorder(4.5)
    ax.tick_params(axis="x", which="both", length=0, labelbottom=False)


def cat_x(p, ax, xd):
    lo, hi = ax.get_xlim()
    return p["x0"] + (xd - lo) / (hi - lo) * p["w"]


def title(fig, H, p):
    """Panel title centred on its pen advance: the name at 10 pt, the upright subscript (N/C) at 7.5 pt at the
    name's pen advance, its baseline 0.22 em of the name lower (make_figS7_clean.header())."""
    name, sub = p["title"]
    parts = [(name, FS["title"], 0.0)] + ([(sub, FS["sub"], SUB_DROP * FS["title"] * PT)] if sub else [])
    x = p["x0"] + p["w"] / 2 - sum(advance_mm(s, sz) for s, sz, _d in parts) / 2
    for i, (s, sz, drop) in enumerate(parts):
        ftext(fig, H, x, p["title_base"] + drop, s, fontsize=sz, ha="left", va="baseline",
              gid=f"{'title' if i == 0 else 'sub'}:{p['key']}")
        x += advance_mm(s, sz)


def names(fig, H, p, ax, labs, anchors):
    """Category names, their ink centred on the category (anchors: pen origins in mm, for the PDF check)."""
    role = "cat" if p["kind"] == "com" else "name"
    for i, s in enumerate(labs):
        xc = cat_x(p, ax, i)
        x0, y0, x1, y1 = ink_mm(s, FS["tick"])
        if p["names"] == "rot":
            # reading upward, pen end tickpad below the frame; the glyphs' bottom-to-top extent runs along the page
            # x and is centred on the category (matplotlib's own centring uses the line box, whose descender space
            # would put the ink 0.33 mm left of the category)
            xy = (xc + (y0 + y1) / 2, p["name_end"] + advance_mm(s, FS["tick"]))
            ftext(fig, H, *xy, s, fontsize=FS["tick"], rotation=90, rotation_mode="anchor", ha="left", va="baseline",
                  gid=f"{role}:{p['key']}:{i}")
        else:
            # horizontal: the ink, not the pen advance, centred (Arial's '1' has a wide right bearing: advance
            # centring would put 'CE1' 0.2 mm left), as for the rotated names
            xy = (xc - (x0 + x1) / 2, p["names_base"])
            ftext(fig, H, *xy, s, fontsize=FS["tick"], ha="left", va="baseline", gid=f"{role}:{p['key']}:{i}")
        anchors[(p["key"], i)] = xy


def draw(fig, H, D, L, labels):
    axes, rec, first, md_p95 = {}, [], None, None
    for p in L["panels"]:
        rect = [p["x0"] / W, (H - p["top"] - p["h"]) / H, p["w"] / W, p["h"] / H]
        ax = fig.add_axes(rect, sharey=first if p["kind"] == "bead" else None)
        style_axes(ax)
        if p["kind"] == "bead":
            first = first or ax
            draw_bead(ax, D, p["t"], p["term"], rec)
        else:
            md_p95 = draw_com(ax, D, p["term"], rec)
        ax.set_xticks(range(len(labels[p["key"]])))
        ax.tick_params(axis="y", which="both", labelleft=p["ylabels"])
        axes[p["key"]] = ax
    first.set_ylim(0, YMAX)                              # one y scale for every bead panel
    first.yaxis.set_major_locator(ticker.MultipleLocator(YSTEP))
    for p in L["panels"]:
        title(fig, H, p)
        names(fig, H, p, axes[p["key"]], labels[p["key"]], L.setdefault("anchors", {}))
    for h in L["heads"]:
        x = h["x"] if h["align"] == "left" else h["x"] - advance_mm(h["text"], FS["head"], "bold") / 2
        ftext(fig, H, x, h["base"], h["text"], fontsize=FS["head"], fontweight="bold", ha="left", va="baseline",
              gid=f"head:{h['term']}")
    for yl in L["ylabs"]:
        # rotated like an axis label: the box's descender side (page right) at x_right, centred on yc
        ftext(fig, H, yl["x_right"], yl["yc"], yl["text"], fontsize=FS["axis"], rotation=90, rotation_mode="anchor",
              ha="center", va="bottom", gid=f"ylab:{yl['key']}")
    return axes, rec, md_p95


@contextlib.contextmanager
def agg_rotation_fix(fig, texts):
    """PNG only. matplotlib's Agg renderer (backend_agg.draw_text: x = round(x + xo + xd)) adds the text bitmap's left
    offset xo (the first glyph's left side bearing) to the page x whatever the angle; for a 90-degree text it belongs
    to the reading direction. Unfixed, the PNG puts every rotated text xo right of and xo below the position the PDF
    (and Ghostscript) give it: 0.06-0.25 mm for the 9-pt names. While the PNG is written, each 90-degree text is moved
    by (-xo, +xo) px; the PDF is written before, from the unmoved texts."""
    from matplotlib.backends.backend_agg import get_hinting_flag
    from matplotlib.transforms import Affine2D
    ren = fig.canvas.get_renderer()
    moved = []
    for t, _role in texts:
        if abs(t.get_rotation() % 360 - 90) > 1e-9 or "$" in t.get_text():
            continue
        font = ren._prepare_font(t.get_fontproperties())
        font.set_text(t.get_text(), 0, flags=get_hinting_flag())
        xo = font.get_bitmap_offset()[0] / 64.0
        moved.append((t, t.get_transform(), xo))
        t.set_transform(t.get_transform() + Affine2D().translate(-xo, xo))
    try:
        yield [xo * K_MM for _t, _tr, xo in moved]
    finally:
        for t, tr, _xo in moved:
            t.set_transform(tr)


def drawn_texts(fig):
    """(Text, role) for every text this figure draws."""
    out = []
    for t in fig.texts:
        if t.get_visible() and t.get_text().strip():
            out.append((t, (t.get_gid() or "fig").split(":")[0]))
    for leg in fig.legends:
        out += [(t, "legend") for t in leg.get_texts() if t.get_visible() and t.get_text().strip()]
    for ax in fig.axes:
        for axis in (ax.xaxis, ax.yaxis):
            for tick in axis._update_ticks():
                for lab in (tick.label1, tick.label2):
                    if lab.get_visible() and lab.get_text().strip():
                        out.append((lab, "tick"))
        for t in (ax.title, ax._left_title, ax._right_title, ax.xaxis.label, ax.yaxis.label, *ax.texts):
            if t.get_visible() and t.get_text().strip():
                out.append((t, "axes-text"))
    return out


def main():
    """Generate the intrinsic fluctuation figure."""

    OUT.mkdir(parents=True, exist_ok=True)

    setup_style()

    with np.load(DATA) as data:

        labels = panel_labels(data)

        fig = plt.figure(
            figsize=(W / 25.4, 150 / 25.4),
            dpi=DPI
        )

        measurements = measure(fig)
        layout = layout_clean(measurements, labels)

        height = layout["H"]

        fig.set_size_inches(
            W / 25.4,
            height / 25.4
        )

        axes, _, md_p95 = draw(
            fig, height, data, layout, labels
        )

        add_legend(fig, height)

        fig.canvas.draw()

        texts = drawn_texts(fig)

        stem = OUT / "intrinsic_fluctuations"

        pdf = stem.with_suffix(".pdf")
        png = stem.with_suffix(".png")

        fig.savefig(
            pdf,
            metadata={"CreationDate": None}
        )

        with agg_rotation_fix(fig, texts):
            fig.savefig(png, dpi=DPI)

        print(f"Figure size: {W:.1f} x {height:.2f} mm")
        print(f"Number of panels: {len(axes)}")
        print(f"Restrained MD COM 95th percentile: {md_p95:.6f} Å")
        print(f"Saved {pdf}")
        print(f"Saved {png}")

        plt.close(fig)


if __name__ == "__main__":
    main()
