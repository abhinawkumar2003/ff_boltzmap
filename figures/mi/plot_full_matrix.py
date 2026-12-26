"""Plot full-molecule BAT mutual information matrices."""

import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from matplotlib.collections import LineCollection
from matplotlib.colors import BoundaryNorm, ListedColormap, to_hex, to_rgb
from matplotlib.font_manager import FontProperties, findfont
from matplotlib.ft2font import FT2Font, Kerning
from matplotlib.patches import PathPatch, Rectangle
from matplotlib.path import Path as MPath
from matplotlib.text import Text
from matplotlib.textpath import TextPath
from matplotlib.ticker import FuncFormatter, NullLocator

from figures import plot_style as ns
import bat_coordinates as bat

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/figS09"
DATA = ROOT / "outputs/fig08/mi_matrices.npz"

TIERS = ("ref", "nosel", "com", "k16", "k64")

CORNER_DECISION = {}
_CB_METRICS = {}
PDF_RUNS = []


W = 142.4


PRINT_W = 132.08


PRINT_SCALE = PRINT_W / W


H_MAX = 199.0


PRINT_H_MAX = 185.0


DPI = 600


PT = 25.4 / 72


INK = "black"


S = dict(lab=9.0, sub=7.0, title=10.0, letter=12.0, corner=10.0, cbt=9.0, cb=10.0)


CORNER_SIZES = (10.0, 9.0)


SUB_DROP = 0.22


MIN_PT = 7.0


LW = dict(frame=1.0, block=0.5, diag=0.55, cbframe=1.0, tick=0.8, cbticklen=3.5, cbtickpad=3.0, divider=0.5)


XLAB_GAP = 1.6


BLOCK_LINE = "#8a8a8a"


DIAG = "#e3e3e3"


X0, RIGHT, TOP, BOTTOM = 0.3, 0.4, 0.4, 0.6


LPAD = 3.0 * PT


GAP = 5.0


GAPY = 3.0


TITLE_GAP = 2.3


LETTER_DX = 1.0


CORNER_INSET = 1.0


CORNER_CLEAR = 0.3


LABEL_CENTRE = "name"


CB_THICK = 2.4


CB_GAP = 3.0


TICK_GAP = 1.5


H_ROUND = 0.1


BEADS = ["BB_n", "SC1_n", "SC2_n", "SC3_n", "BB_c", "SC1_c", "SC2_c", "SC3_c"]


DEC_SIZES = [14, 15, 10, 10, 19, 15, 10, 10]


KIND_RANK = {"bond": 0, "angle": 1, "torsion": 2}


TITLE = {"ref": [("Reference MD", "normal")],
         "tf": [("Teacher forcing", "normal")],
         "nosel": [("No selection", "normal")],
         "com": [("COM penalty (", "normal"), ("K", "italic"), (" = 1)", "normal")],
         "k16": [("+ Energy selection (", "normal"), ("K", "italic"), (" = 16)", "normal")],
         "k64": [("+ Energy selection (", "normal"), ("K", "italic"), (" = 64)", "normal")]}


EDGES = {"log": [0.0, 0.02, 0.05, 0.1, 0.2, 0.4, 0.8, 1.6],
         "linear": [round(0.02 * k, 2) for k in range(11)]}


def load_decoder():
    """Load generated matrices in publication display order."""
    rows = bat.decoder_coordinates()

    with np.load(DATA) as z:
        assert list(z["beads"]) == BEADS
        assert list(z["id"]) == [r["id"] for r in rows]

        bi = z["bead_idx"].astype(int)
        src = {e: z[f"MI__{e}"] for e in TIERS}

    perm = []

    for b in range(len(BEADS)):
        cols = np.flatnonzero(bi == b)

        perm.extend(sorted(
            cols,
            key=lambda c: (
                KIND_RANK[rows[c]["kind"]],
                int(rows[c]["delta"]),
            ),
        ))

    perm = np.array(perm)
    blocks = blocks_of(bi[perm])

    return dict(
        n=len(rows),
        beads=BEADS,
        blocks=blocks,
        sizes=[s for _, s in blocks],
        perm=perm,
        disp={
            e: src[e][np.ix_(perm, perm)]
            for e in TIERS
        },
    )


def blocks_of(bead_idx):
    starts = [int(np.flatnonzero(bead_idx == b)[0]) for b in range(len(BEADS))]
    sizes = [int((bead_idx == b).sum()) for b in range(len(BEADS))]
    return list(zip(starts, sizes))


def panel_matrix(D, maps, e):
    """The plotted matrix (display order): split = reference above the diagonal, tier e below it."""
    if maps == "full":
        M = D["disp"][e].copy()
    else:
        i, j = np.indices((D["n"], D["n"]))
        M = np.where(j > i, D["disp"]["ref"], D["disp"][e])
    np.fill_diagonal(M, np.nan)
    return M


def make_scale(kind):
    e = np.array(EDGES[kind], dtype=float)
    nb = len(e) - 1
    base = plt.get_cmap("Blues")
    cols = base(np.linspace(0.0, 0.85, nb))
    cmap = ListedColormap(cols, name=f"mi_{kind}")
    cmap.set_under(cols[0])
    cmap.set_over(base(1.0))
    cmap.set_bad(DIAG)
    return dict(kind=kind, edges=e, nb=nb, colors=cols, over=np.array(base(1.0)), cmap=cmap,
                norm=BoundaryNorm(e, ncolors=nb), ramp=np.linspace(0.0, 0.85, nb))


def bins_of(M, sc):
    """Bin of every cell: 0 .. nb-1 in range (below 0 -> 0), nb = over (>= last edge), -1 = diagonal."""
    e = sc["edges"]
    b = np.searchsorted(e, np.nan_to_num(M, nan=-1.0), side="right") - 1
    b = np.clip(b, 0, len(e) - 1)
    b[np.isnan(M)] = -1
    return b


def expected_rgb(M, sc):
    """Colour of every cell by matplotlib's own BoundaryNorm + colormap (an independent route)."""
    rgb = np.array(sc["cmap"](sc["norm"](np.nan_to_num(M, nan=0.0))))[..., :3]
    rgb[np.isnan(M)] = to_rgb(DIAG)
    return rgb


def tick_text(v, sc):
    if abs(v) < 1e-12:
        return "0"
    return f"{v:g}" if sc["kind"] == "log" else f"{v:.2f}"


def fprop(size, style="normal", weight="normal"):
    return FontProperties(family=plt.rcParams["font.family"], size=size, style=style, weight=weight)


def advance_mm(s, size, style="normal", weight="normal"):
    """Pen advance of s in mm (glyph advances plus kerning), as S7 clean's advance_mm."""
    font = FT2Font(findfont(fprop(size, style, weight)))
    font.set_size(size, 72)
    adv, prev = 0.0, None
    for ch in s:
        gi = font.get_char_index(ord(ch))
        if prev is not None:
            adv += font.get_kerning(prev, gi, Kerning.DEFAULT) / 64.0
        adv += font.load_char(ord(ch)).linearHoriAdvance / 65536.0
        prev = gi
    return adv * PT


def ink_mm(s, size, style="normal", weight="normal"):
    """Glyph-outline extents of s relative to its pen origin: x0, x1, y0, y1 in mm (y up)."""
    if not s.strip():
        return None
    e = TextPath((0, 0), s, prop=fprop(size, style, weight)).get_extents()
    return e.x0 * PT, e.x1 * PT, e.y0 * PT, e.y1 * PT


def compose(parts):
    """parts [(text, size, style, weight, drop_mm)] set one after another at the pen advance. Returns
    the parts with their pen offset u, the composite ink box (U0, U1, V0, V1) in its own frame (u along
    the advance, v up; mm from the pen start on the first baseline) and the total advance."""
    out, u = [], 0.0
    U0 = V0 = np.inf
    U1 = V1 = -np.inf
    for s, size, style, weight, drop in parts:
        ink = ink_mm(s, size, style, weight)
        if ink is not None:
            U0, U1 = min(U0, u + ink[0]), max(U1, u + ink[1])
            V0, V1 = min(V0, ink[2] - drop), max(V1, ink[3] - drop)
        out.append(dict(s=s, size=size, style=style, weight=weight, drop=drop, u=u, ink=ink))
        u += advance_mm(s, size, style, weight)
    return out, (U0, U1, V0, V1), u


def bead_parts(b):
    name, res = b.split("_")
    return [(name, S["lab"], "normal", "normal", 0.0),
            (res.upper(), S["sub"], "normal", "normal", SUB_DROP * S["lab"] * PT)]


def title_parts(e):
    return [(s, S["title"], st, "normal", 0.0) for s, st in TITLE[e]]


def letter_parts(k):
    return [(f"({'abcdefgh'[k]})", S["letter"], "normal", "bold", 0.0)]


class MM:
    """Figure laid out in millimetres from the top-left corner (as S7 / Fig 6 clean)."""

    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W / 25.4, h / 25.4))

    def axes(self, x, y_top, w, h):
        return self.fig.add_axes([x / W, (self.h - y_top - h) / self.h, w / W, h / self.h])

    def text(self, x, y, s, **kw):              # y = baseline, from the top
        return self.fig.text(x / W, 1 - y / self.h, s, **kw)


def place(L, comp, x, y, rotation=0, group="", rec=None, role=""):
    """Set a composite with its pen start at (x, y) (mm, y from the top). rotation 90 reads upward:
    the advance runs up the page and 'down' (the subscript drop) points right. Records the predicted
    ink box of every part and of the whole, in page mm (x0, x1, y0, y1 with y from the top)."""
    parts, _box, _adv = comp
    arts, boxes, pens = [], [], []
    for p in parts:
        if rotation == 0:
            xx, yy = x + p["u"], y + p["drop"]
        else:
            xx, yy = x + p["drop"], y - p["u"]
        pens.append((xx, yy))
        t = L.text(xx, yy, p["s"], fontsize=p["size"], fontstyle=p["style"], fontweight=p["weight"],
                   ha="left", va="baseline", rotation=rotation, rotation_mode="anchor", color=INK,
                   gid=group)
        arts.append(t)
        if p["ink"] is not None:
            x0, x1, y0, y1 = p["ink"]
            if rotation == 0:
                boxes.append((xx + x0, xx + x1, yy - y1, yy - y0))
            else:
                boxes.append((xx - y1, xx - y0, yy - x1, yy - x0))
    union = (min(b[0] for b in boxes), max(b[1] for b in boxes), min(b[2] for b in boxes),
             max(b[3] for b in boxes))
    if rec is not None:
        rec.append(dict(group=group, role=role, rotation=rotation,
                        texts=[p["s"] for p in parts if p["ink"] is not None],
                        sizes=[p["size"] for p in parts if p["ink"] is not None],
                        styles=[p["style"] for p in parts if p["ink"] is not None],
                        pens=[q for q, p in zip(pens, parts) if p["ink"] is not None],
                        parts=boxes, ink=union))
    return arts, union


def runs_path(mask, extra=None):
    """Compound path of the True cells of mask, one rectangle per run along a row (data units), plus the
    closed polygons in extra (vertex lists, wound the same way round as the rectangles)."""
    verts, codes = [], []
    for i in range(mask.shape[0]):
        d = np.diff(np.concatenate([[0], mask[i].astype(int), [0]]))
        for j0, j1 in zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)):
            verts += [(j0, i), (j1, i), (j1, i + 1), (j0, i + 1), (j0, i)]
            codes += [MPath.MOVETO, MPath.LINETO, MPath.LINETO, MPath.LINETO, MPath.CLOSEPOLY]
    for poly in extra or []:
        verts += list(poly) + [poly[0]]
        codes += [MPath.MOVETO] + [MPath.LINETO] * (len(poly) - 1) + [MPath.CLOSEPOLY]
    return MPath(np.array(verts, float), codes) if verts else None


def diag_underlay(b):
    """Hidden triangles under the grey diagonal cells (build_notes.md decision 4). Each grey cell (i, i)
    is cut into four triangles, from its centre to each edge; a triangle carries the colour layers of the
    cell across its edge (none at the map frame: the lowest colour). Anti-aliasing then mixes, on every
    edge of a grey cell, only the grey and the colour of the cell across that edge: no darker hairline
    (a darker hidden colour) and no lighter halo (the lowest colour) at any edge. Every triangle is wound
    like the rectangles of runs_path (top edge in +x first), so that a renderer that sums signed coverage
    (Agg) closes the edges it shares with them without a seam. Returns {bin k: triangles in bin >= k}."""
    n = len(b)
    out = {}
    for i in range(n):
        c = (i + 0.5, i + 0.5)                   # (x, y) = (column, row), data units
        tri = {(i - 1, i): [(i, i), (i + 1, i), c],              # top edge: the cell above (upper)
               (i, i + 1): [(i + 1, i), (i + 1, i + 1), c],      # right edge: the cell to the right (upper)
               (i + 1, i): [(i + 1, i + 1), (i, i + 1), c],      # bottom edge: the cell below (lower)
               (i, i - 1): [(i, i + 1), (i, i), c]}              # left edge: the cell to the left (lower)
        for (p, q), pts in tri.items():
            if 0 <= p < n and 0 <= q < n:
                for k in range(1, int(b[p, q]) + 1):
                    out.setdefault(k, []).append(pts)
    return out


def draw_map(ax, M, sc, blocks):
    n = len(M)
    ax.set_xlim(0, n)
    ax.set_ylim(n, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    b = bins_of(M, sc)
    tris = diag_underlay(b)                      # under the grey diagonal: see diag_underlay
    cols = list(sc["colors"]) + [sc["over"]]
    ax.add_patch(Rectangle((0, 0), n, n, facecolor=cols[0], edgecolor="none", lw=0, zorder=1.0,
                           snap=False))
    for k in range(1, sc["nb"] + 1):             # every cell of bin k or higher: no white seams
        p = runs_path(b >= k, tris.get(k))
        if p is not None:
            ax.add_patch(PathPatch(p, facecolor=cols[k], edgecolor="none", lw=0, zorder=1.0 + 0.01 * k,
                                   snap=False))
    ax.add_patch(PathPatch(runs_path(b == -1), facecolor=DIAG, edgecolor="none", lw=0, zorder=1.5,
                           snap=False))
    segs = []
    for s0, _nb in blocks[1:]:                   # bead-block boundaries across the whole map
        segs += [[(0, s0), (n, s0)], [(s0, 0), (s0, n)]]
    ax.add_collection(LineCollection(segs, colors=BLOCK_LINE, linewidths=LW["block"], zorder=2.0,
                                     capstyle="butt"))
    for s0, nb in blocks:                        # within-bead blocks outlined
        ax.add_patch(Rectangle((s0, s0), nb, nb, fill=False, edgecolor=INK, lw=LW["diag"], zorder=3.0,
                               joinstyle="miter", snap=False))
    for sp in ax.spines.values():                # 1-pt frame on top
        sp.set_visible(True)
        sp.set_linewidth(LW["frame"])
        sp.set_color(INK)
        sp.set_zorder(7)
    return b


def corner_label(ax, s, where, box, n, rec):
    """Bold label inside a corner, its ink CORNER_INSET from the two map edges."""
    x_map, y_map, P = box
    cell = P / n
    x0, x1, y0, y1 = ink_mm(s, S["corner"], weight="bold")
    if where == "tr":
        xp, yb = x_map + P - CORNER_INSET - x1, y_map + CORNER_INSET + y1
    else:
        xp, yb = x_map + CORNER_INSET - x0, y_map + P - CORNER_INSET + y0
    t = ax.text((xp - x_map) / cell, (yb - y_map) / cell, s, fontsize=S["corner"], fontweight="bold",
                ha="left", va="baseline", color=INK, zorder=6, gid=f"corner:{where}:{x_map:.3f}:{y_map:.3f}")
    rec.append(dict(text=s, where=where, art=t, ink=(xp + x0, xp + x1, yb - y1, yb - y0)))
    return t


def tick_subset(sc, length):
    """Every edge if the labels stay TICK_GAP apart, else every 2nd, 3rd, ... edge."""
    e = sc["edges"]
    labs = [tick_text(v, sc) for v in e]
    wid = [ink_mm(s, S["cbt"])[1] - ink_mm(s, S["cbt"])[0] for s in labs]
    pos = [length * k / sc["nb"] for k in range(len(e))]
    for step in range(1, len(e)):
        keep = list(range(0, len(e), step))
        gaps = [(pos[b] - wid[b] / 2) - (pos[a] + wid[a] / 2) for a, b in zip(keep, keep[1:])]
        if min(gaps) >= TICK_GAP:
            return keep, min(gaps)
    raise SystemExit("no colour-bar tick labels fit")


def colour_bar(L, sc, x, y_top, length, over):
    """Horizontal bar: the bins over `length` mm from x (equal steps), the over triangle (if any)
    CB_THICK long beyond the right end; ticks below (outward: inward ticks would cover the white bin
    dividers), with S10's tick metrics (0.8 pt wide, 3.5 pt long, labels 3.0 pt from the tick) and a
    1.0-pt frame. The label 'MI (nats)' is placed by place_cb_label (S10's x-label rule)."""
    f = CB_THICK / length if over else 0.0
    cax = L.axes(x, y_top, length * (1 + f), CB_THICK)   # matplotlib 3.10 fits the triangle inside
    sm = matplotlib.cm.ScalarMappable(norm=sc["norm"], cmap=sc["cmap"])
    kw = dict(extend="max", extendfrac=f) if over else dict(extend="neither")
    cb = L.fig.colorbar(sm, cax=cax, orientation="horizontal", spacing="uniform", drawedges=True, **kw)
    cb.solids.set_rasterized(False)
    cb.dividers.set_color("white")
    cb.dividers.set_linewidth(LW["divider"])
    keep, gap = tick_subset(sc, length)
    cb.set_ticks(sc["edges"][keep])
    cb.ax.xaxis.set_minor_locator(NullLocator())
    cb.ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: tick_text(v, sc)))
    cb.ax.tick_params(labelsize=S["cbt"], length=LW["cbticklen"], width=LW["tick"],
                      pad=LW["cbtickpad"], colors=INK, direction="out")
    cb.outline.set_linewidth(LW["cbframe"])
    cb.outline.set_edgecolor(INK)
    return cb, dict(x=x, y_top=y_top, length=length, thick=CB_THICK, triangle=over,
                    triangle_mm=CB_THICK if over else 0.0, ticks=[float(v) for v in sc["edges"][keep]],
                    tick_labels=[tick_text(v, sc) for v in sc["edges"][keep]], min_label_gap_mm=gap)


def cb_label_parts():
    return [("MI (nats)", S["cb"], "normal", "normal", 0.0)]


def cb_metrics(sc):
    """Probe figure: mm below the bar's lower edge of (tb) the tick labels' baseline, as matplotlib sets
    the 9-pt labels 3.5 + 3.0 pt below the bar, and (below) the bottom of the layout box of the label
    'MI (nats)', whose ink top is XLAB_GAP below that baseline (S10: x-label ink 1.6 mm below the digits)."""
    if sc["kind"] not in _CB_METRICS:
        L = MM(60.0)
        cb, info = colour_bar(L, sc, 20.0, 10.0, 80.0, False)
        L.fig.canvas.draw()
        rend = L.fig.canvas.get_renderer()
        bases = []
        for t in cb.ax.xaxis.get_ticklabels():
            if not t.get_visible() or not t.get_text().strip():
                continue
            bb = t.get_window_extent(rend)
            _bbox, _info, d = t._get_layout(rend)            # descent below the baseline, display units
            bases.append(L.h - (bb.y0 + d) / L.fig.dpi * 25.4)
        if not bases or max(bases) - min(bases) > 1e-6:
            raise SystemExit(f"color-bar tick labels are not on one baseline: {bases}")
        tb = bases[0] - (info["y_top"] + CB_THICK)
        c = compose(cb_label_parts())
        yb = info["y_top"] + CB_THICK + tb + XLAB_GAP + c[1][3]
        arts, _u = place(L, c, 30.0, yb)
        L.fig.canvas.draw()
        bot = max(L.h - a.get_window_extent(rend).y0 / L.fig.dpi * 25.4 for a in arts)
        _CB_METRICS[sc["kind"]] = dict(tb=tb, below=bot - (info["y_top"] + CB_THICK))
        plt.close(L.fig)
    return _CB_METRICS[sc["kind"]]


def cb_below(sc):
    """mm from the bar's lower edge to the bottom of the 'MI (nats)' label box (probe figure)."""
    return cb_metrics(sc)["below"]


def place_cb_label(L, sc, info, rec):
    """'MI (nats)' centred (ink) under the bins, its ink top XLAB_GAP below the tick labels' baseline."""
    c = compose(cb_label_parts())
    yb = info["y_top"] + CB_THICK + cb_metrics(sc)["tb"] + XLAB_GAP + c[1][3]
    xc = info["x"] + info["length"] / 2
    place(L, c, xc - (c[1][0] + c[1][1]) / 2, yb, group="cblabel", rec=rec, role="cblabel")
    return yb


def geometry(spec, D, sc, P=None):
    """Map size and positions (mm). The maps are as large as the page allows: W mm wide, at most
    H_MAX mm high; when the height limits them, the grid is centred on the page. Here the width limits
    them: P = (W - X0 - RIGHT - YL - GAP) / 2."""
    npan = len(spec["panels"])
    nrow = {4: 2, 5: 3}[npan]
    labs = {b: compose(bead_parts(b)) for b in D["beads"]}
    wlab = max(c[1][1] - c[1][0] for c in labs.values())
    YL = XL = wlab + LPAD
    heads = [compose(title_parts(e)) for e in spec["panels"]] + [compose(letter_parts(k))
                                                                 for k in range(npan)]
    asc = max(c[1][3] for c in heads)            # ink top above the title / letter baseline
    over = any(np.nanmax(panel_matrix(D, spec["maps"], e)) >= sc["edges"][-1] for e in spec["panels"])
    p_w = (W - X0 - RIGHT - YL - GAP) / 2
    if nrow == 2:
        fixed = TOP + 2 * (asc + TITLE_GAP + XL) + GAPY + CB_GAP + CB_THICK + cb_below(sc) + BOTTOM
    else:
        fixed = TOP + 3 * (asc + TITLE_GAP + XL) + 2 * GAPY + BOTTOM
    p_h = (H_MAX - fixed) / nrow
    if P is None:
        P = min(p_w, p_h)
    limit = "width" if p_w <= p_h else "height"
    xg = X0 if P >= p_w - 1e-9 else (W - (YL + 2 * P + GAP)) / 2
    xs = [xg + YL, xg + YL + P + GAP]
    ys, y = [], TOP
    for _r in range(nrow):
        ys.append(y + asc + TITLE_GAP)
        y = ys[-1] + P + XL + GAPY
    slots = [(xs[k % 2], ys[k // 2]) for k in range(npan)]
    if nrow == 2:
        cbx, cby = (xs[0] + xs[1]) / 2, ys[-1] + P + XL + CB_GAP
    else:                                        # sixth slot, centred on its map square
        cbx, cby = xs[1], ys[2] + P / 2 - (CB_THICK + cb_below(sc)) / 2
    return dict(nrow=nrow, P=P, p_w=p_w, p_h=p_h, limit=limit, YL=YL, XL=XL, asc=asc, xg=xg, xs=xs,
                ys=ys, slots=slots, cb=(cbx, cby), over=over, labs=labs)


def draw_figure(spec, D, sc, G, H):
    L = MM(H)
    n, P = D["n"], G["P"]
    cell = P / n
    rec = dict(maps=[], texts=[], corners=[], cb=None)
    for k, e in enumerate(spec["panels"]):
        x, y = G["slots"][k]
        ax = L.axes(x, y, P, P)
        M = panel_matrix(D, spec["maps"], e)
        bins = draw_map(ax, M, sc, D["blocks"])
        letter = "abcdefgh"[k]
        m = dict(ax=ax, M=M, bins=bins, e=e, letter=letter, box=(x, y, P), col=k % 2, row=k // 2)
        rec["maps"].append(m)
        if spec["maps"] == "split":
            corner_label(ax, "MD", "tr", (x, y, P), n, rec["corners"])
            corner_label(ax, "Flow", "bl", (x, y, P), n, rec["corners"])
            rec["corners"][-2]["map"] = rec["corners"][-1]["map"] = k
        # title, centred (ink) over the map, and the panel letter on the same baseline
        yb = y - TITLE_GAP
        c = compose(title_parts(e))
        place(L, c, x + P / 2 - (c[1][0] + c[1][1]) / 2, yb, group=f"title:{letter}", rec=rec["texts"],
              role="title")
        c = compose(letter_parts(k))
        xl = G["xg"] if k % 2 == 0 else x - GAP + LETTER_DX
        place(L, c, xl - c[1][0], yb, group=f"letter:{letter}", rec=rec["texts"], role="letter")
        # bead labels: left of the first column (horizontal, right-aligned), under every map (rotated)
        for bi, (s0, nb) in enumerate(D["blocks"]):
            c = G["labs"][D["beads"][bi]]
            U0, U1, V0, V1 = c[1]
            if LABEL_CENTRE == "name":           # centre the name's ink across the baseline
                V0, V1 = c[0][0]["ink"][2], c[0][0]["ink"][3]
            if k % 2 == 0:
                cy = y + (s0 + nb / 2) * cell
                place(L, c, x - LPAD - U1, cy + (V0 + V1) / 2, group=f"ylab:{letter}:{bi}",
                      rec=rec["texts"], role=f"ylabel:{D['beads'][bi]}")
                rec["texts"][-1].update(block_centre=cy, map=k)
            cx = x + (s0 + nb / 2) * cell
            place(L, c, cx + (V0 + V1) / 2, y + P + LPAD + U1, rotation=90,
                  group=f"xlab:{letter}:{bi}", rec=rec["texts"], role=f"xlabel:{D['beads'][bi]}")
            rec["texts"][-1].update(block_centre=cx, map=k)
    cbx, cby = G["cb"]
    cb, info = colour_bar(L, sc, cbx, cby, P, G["over"])
    rec["cb"] = dict(cb=cb, **info)
    rec["cb"]["label_baseline"] = place_cb_label(L, sc, info, rec["texts"])
    rec["cb"]["tick_baseline"] = cby + CB_THICK + cb_metrics(sc)["tb"]
    return L, rec


def page_extent(L):
    """Ink-box extent of everything drawn (mm from the top-left): left, right, top, bottom."""
    L.fig.canvas.draw()
    bb = L.fig.get_tightbbox(L.fig.canvas.get_renderer())       # inches
    return bb.x0 * 25.4, bb.x1 * 25.4, L.h - bb.y1 * 25.4, L.h - bb.y0 * 25.4


def corner_hidden(rec, sc, blocks):
    """Largest MI under each corner label's layout box (the text's window extent, as check_corners),
    per panel; whether every box lies in its own triangle, off the diagonal; and the clearance (mm) of
    its ink from the two block lines that bound its corner block (MD: the start of the last block and
    the end of the first; Flow: the end of the first block and the start of the last)."""
    rend = rec["maps"][0]["ax"].figure.canvas.get_renderer()
    out = []
    first_end, last_start = blocks[0][0] + blocks[0][1], blocks[-1][0]
    for c in rec["corners"]:
        m = rec["maps"][c["map"]]
        x_map, y_map, P = m["box"]
        cell = P / len(m["M"])
        x0, x1, y0, y1 = c["ink"]
        if c["where"] == "tr":
            clear = (x0 - (x_map + last_start * cell), (y_map + first_end * cell) - y1)
        else:
            clear = ((x_map + first_end * cell) - x1, y0 - (y_map + last_start * cell))
        bb = c["art"].get_window_extent(rend).transformed(m["ax"].transData.inverted())
        x0, x1 = sorted((bb.x0, bb.x1))
        y0, y1 = sorted((bb.y0, bb.y1))
        r0, r1, c0, c1 = int(np.floor(y0)), int(np.ceil(y1)), int(np.floor(x0)), int(np.ceil(x1))
        cells = m["M"][r0:r1, c0:c1]
        ii, jj = np.indices(cells.shape)
        ii, jj = ii + r0, jj + c0
        tri = bool((jj > ii).all() if c["text"] == "MD" else (jj < ii).all())
        diag = bool(np.isnan(cells).any())
        out.append(dict(panel=m["letter"], text=c["text"], rows=(r0 + 1, r1), cols=(c0 + 1, c1),
                        max=float(np.nanmax(cells)) if not diag else np.inf, tri=tri, diag=diag,
                        clear=min(clear)))
    return out


def build(spec, D, sc):
    """Geometry, then two passes: the first measures how far the type reaches down, the second is the
    figure, its page height = that depth + BOTTOM rounded up to H_ROUND mm (maps shrunk if it would
    exceed H_MAX). Corner labels, bold, inside the corners as in the original: the first size of
    CORNER_SIZES (10, then 9 pt) at which no cell >= the first edge (0.02 nats) lies under a label box in
    any panel AND every label's ink stays CORNER_CLEAR inside its corner block (as the original's 8-pt
    labels did); if none, the build stops (an outside placement would need a decision; not needed for
    these data: see CORNER_DECISION)."""
    for size in CORNER_SIZES:
        S["corner"] = size
        G = geometry(spec, D, sc)
        for _it in range(6):
            L, rec = draw_figure(spec, D, sc, G, H_MAX + 40.0)
            bottom = page_extent(L)[3]
            plt.close(L.fig)
            H = math.ceil((bottom + BOTTOM) / H_ROUND - 1e-9) * H_ROUND
            if H <= H_MAX + 1e-9:
                break
            G = geometry(spec, D, sc, P=G["P"] - (H - H_MAX) / G["nrow"] - 1e-6)
        else:
            raise SystemExit(f"{spec['stem']}: no map size fits the {H_MAX} mm page")
        L, rec = draw_figure(spec, D, sc, G, H)
        L.fig.canvas.draw()
        hid = corner_hidden(rec, sc, D["blocks"])
        hide_ok = all(h["max"] < sc["edges"][1] and h["tri"] and not h["diag"] for h in hid)
        fit_ok = all(h["clear"] >= CORNER_CLEAR for h in hid)
        CORNER_DECISION.setdefault("tried", []).append(
            dict(size=size, worst_hidden_mi=round(max(h["max"] for h in hid), 4), hides_none=hide_ok,
                 min_block_line_clearance_mm=round(min(h["clear"] for h in hid), 3), inside_blocks=fit_ok,
                 ok=hide_ok and fit_ok))
        if CORNER_DECISION["tried"][-1]["ok"]:
            CORNER_DECISION.update(size=size, place="inside", hidden=hid)
            return L, rec, G, H
        plt.close(L.fig)
    raise SystemExit("corner labels hide a cell >= 0.02 nats or leave their corner block at 10 and 9 pt: "
                     f"decision needed (outside placement not implemented). Tried: {CORNER_DECISION['tried']}")


def main():
    ns.apply()
    ns.use_arial(math=False)

    plt.rcParams.update({
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
    })

    spec = dict(
        stem="full_mi_matrix",
        set="decoder",
        maps="split",
        scale="log",
        tf=False,
        panels=["nosel", "com", "k16", "k64"],
    )

    D = load_decoder()
    sc = make_scale("log")

    L, rec, G, H = build(spec, D, sc)

    OUT.mkdir(parents=True, exist_ok=True)
    ns.save(L.fig, str(OUT / spec["stem"]))
    plt.close(L.fig)

    print(f"Figure: {W:g} x {H:.2f} mm")
    print(f"Map size: {G['P']:.3f} mm")
    print(f"Coordinates: {D['n']}")
    print(f"Corner labels: {CORNER_DECISION['size']} pt")
    print("Saved", OUT / "full_mi_matrix.pdf")


if __name__ == "__main__":
    main()
