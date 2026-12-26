"""
Plot within-bead and cross-bead mutual information tables.

Cell colors represent relative deviation from reference MI.
Triangles indicate deviations beyond 1.96 reference standard errors.
"""

import csv
import math
import re
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.collections import QuadMesh
from matplotlib.font_manager import FontProperties
from matplotlib.ft2font import FT2Font, Kerning
from matplotlib.patches import Polygon, Rectangle
from matplotlib.textpath import TextPath

from figures import plot_style as style

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "figS10_S12"

TABLES = ("within", "cross")
FIG = {"within": "S11", "cross": "S12"}
ARROWS = {"within": False, "cross": True}
N_ROWS = {"within": 12, "cross": 16}
BEAD_HEAD = {"within": "Bead", "cross": "Beads"}

STEM = {
    "within": "mi_within_bead_table",
    "cross": "mi_cross_bead_table",
}

TIERS = [
    "no selection",
    "COM-penalty only",
    "K = 16",
    "K = 64",
]

TIER_KEYS = [
    "no_selection", "com_penalty", "k16", "k64"
]


class CheckFailed(ValueError):
    pass


def say(message=""):
    print(message)


def check(ok, message):
    if not ok:
        raise CheckFailed(message)


W = 178.0                                                  # mm, page width (= S10's)
PT = 25.4 / 72                                             # mm per PostScript point
LINEWIDTH_MM = 469.75539 / 72.27 * 25.4                    # the manuscript's \linewidth (TeX pt) = 165.10 mm
PRINT = LINEWIDTH_MM / W                                   # printed size = in-file size x 0.9275 (as S10)
FS_TRY = [round(9.0 - 0.05 * k, 2) for k in range(11)]     # 9.00, 8.95, ..., 8.50 pt: the largest that fits is used
FS_FLOOR = 8.5
SUB_DROP = 0.22                                            # em of the base size (S10)
GAP_MIN = 2.0                                              # mm of white between the ink of neighbouring columns
MARGIN = 0.5                                               # mm, page edge to the rules' ends and the outermost ink
LW_RULE, LW_MID = 1.0, 0.6                                 # pt: top / bottom rule (S10's frame), header rule (as before)
PAD = 1.2                                                  # mm, cell padding on all four sides
ROW_GAP = 0.8                                              # mm of white between the cells of neighbouring rows
RULE_CELL = 1.2                                            # mm from a rule's edge to the nearest cell
HEAD_TOP, HEAD_BOT = 1.3, 1.2                              # mm: top rule to header cap height; descender to header rule
HEAD_PITCH = 1.25                                          # em, the two header lines (as before: linespacing 1.25)
TRI_W, TRI_GAP = 1.8, 1.0                                  # mm: triangle width (equilateral), gap after the number
BAR_GAP, BAR_H, TICK_GAP = 2.0, 2.5, 1.0                   # mm: rule to bar, bar height, bar to tick-label cap height
#                                                            (TICK_GAP: --bare-bar only, the first build's bar)
BAR_FRAME_LW = 1.0                                         # pt, colour-bar frame (S10's axis frame, S9's colour bar)
CB_TICK_LEN, CB_TICK_W, CB_TICK_PAD = 3.5, 0.8, 3.0        # pt: S10's tick length / width / label pad; outward below
#                                                            the bar as S9's colour bar; label cap height at the pad
CAP = 1467 / 2048                                          # Arial cap height, em
BLACK, INK, MID, RULE = "black", "#1A1A1A", "#555555", "#333333"   # the colours of the current tables
FRAME = "black"                                            # colour-bar frame and tick marks (S10's spines, S9's bar)
CLEAR = 0.5                                                # mm, least clearance asserted (check 5)
DPI_PNG = 600
DPI_RASTER = 1200                                          # dpi of the Ghostscript text-only raster (check 5)
TOL_PX = 2                                                 # px at 1200 dpi (0.042 mm): raster box tolerance

CMAP_NAME, CMAP_LO, CMAP_HI = "RdYlGn_r", 0.10, 0.90
BREWER_RDYLGN = ("#a50026", "#d73027", "#f46d43", "#fdae61", "#fee08b", "#ffffbf",
                 "#d9ef8b", "#a6d96a", "#66bd63", "#1a9850", "#006837")     # ColorBrewer RdYlGn, 11 classes
VMAX_REL = 0.50
CB_TICKS = [(0.0, "0"), (0.1, "10"), (0.2, "20"), (0.3, "30"), (0.4, "40"), (0.5, "≥50%")]
CB_LABEL = [("Relative deviation from reference MI (|MI − MI", "n"), ("ref", "sub"), ("| / MI", "n"),
            ("ref", "sub"), (")", "n")]
TIER_HEAD = [[[("no selection", "n")]], [[("COM-penalty", "n")], [("only", "n")]],
             [[("K", "it"), (" = 16", "n")]], [[("K", "it"), (" = 64", "n")]]]
GREEK = {r"\psi": "ψ", r"\varphi": "φ", r"\chi": "χ"}     # matplotlib mathtext: \varphi = U+03C6 (the tables' glyph)

TIER_HEAD_ORIG = [[list(line) for line in h] for h in TIER_HEAD]
TIER_HEAD_TWO_LINE = [[[("no", "n")], [("selection", "n")]]] + TIER_HEAD_ORIG[1:]   # the proposal of fix S2


TIER_HEAD[:] = TIER_HEAD_TWO_LINE
OPT = dict(two_line_header=True, bare_bar=False, out=OUT)


_FT = {}


_EXT = {}


def hex2rgb(h):
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0


def rgb2hex(c):
    return "#" + "".join(f"{int(round(float(v) * 255)):02x}" for v in c)


def fprop(size, italic=False):
    return FontProperties(family=plt.rcParams["font.family"], style="italic" if italic else "normal", size=size)


def ft_font(size, italic=False):
    key = (size, italic)
    if key not in _FT:
        f = FT2Font(font_manager.findfont(fprop(size, italic), fallback_to_default=False))
        f.set_size(size, 72)
        _FT[key] = f
    return _FT[key]


def advance_mm(s, size, italic=False, kern=True):
    """Pen advance of s in mm (glyph advances plus kerning, matplotlib's own layout): where following text starts.
    kern=False: the tabular advance (no kerning), used to place numbers so that their decimal points align (Arial
    kerns the pair '11' by 0.074 em)."""
    font = ft_font(size, italic)
    adv, prev = 0.0, None
    for ch in s:
        gi = font.get_char_index(ord(ch))
        if prev is not None and kern:
            adv += font.get_kerning(prev, gi, Kerning.DEFAULT) / 64.0
        adv += font.load_char(ord(ch)).linearHoriAdvance / 65536.0
        prev = gi
    return adv * PT


def tabular_runs(s, size):
    """A number as upright runs split at every pair of characters the font kerns (Arial: only '11' among the number
    glyphs), so that no kerning applies inside it (fix S1): matplotlib kerns only inside one text object, and the runs
    are placed at their unkerned advances (layout_runs), so every glyph stands at its tabular position."""
    font = ft_font(size, False)
    cuts = [0]
    for i in range(1, len(s)):
        k = font.get_kerning(font.get_char_index(ord(s[i - 1])), font.get_char_index(ord(s[i])), Kerning.DEFAULT)
        if k != 0:
            cuts.append(i)
    cuts.append(len(s))
    runs = [(s[a:b], "n") for a, b in zip(cuts, cuts[1:])]
    if any(abs(advance_mm(t, size) - advance_mm(t, size, kern=False)) > 1e-12 for t, _k in runs):
        raise CheckFailed(f"kerning left inside a run of {s!r}")
    return runs


def sub_size(size):
    return max(0.75 * size, 7.0)


def outline_extents(text, size, italic):
    """Ink box of the glyph outlines (matplotlib TextPath, the font's own curves) in points: x0, x1, y0, y1."""
    key = (text, size, italic)
    if key not in _EXT:
        e = TextPath((0, 0), text, prop=fprop(size, italic)).get_extents()
        _EXT[key] = (e.x0, e.x1, e.y0, e.y1)
    return _EXT[key]


def layout_runs(runs, size):
    """runs [(text, kind)], kind n (upright), it (italic), sub (upright subscript). Returns the placed runs
    [(text, pt, italic, sub, dx, dy_up)] in mm from the pen origin on the baseline, the advance (mm) and the ink box
    (x0, x1, y_lo, y_hi) in mm, y up (TextPath outlines: the ink of every glyph)."""
    out, pen = [], 0.0
    ink = [np.inf, -np.inf, np.inf, -np.inf]
    for text, kind in runs:
        it, sb = kind == "it", kind == "sub"
        s, dy = (sub_size(size), -SUB_DROP * size * PT) if sb else (size, 0.0)
        if text.strip():
            ex0, ex1, ey0, ey1 = outline_extents(text, s, it)
            ink = [min(ink[0], pen + ex0 * PT), max(ink[1], pen + ex1 * PT),
                   min(ink[2], dy + ey0 * PT), max(ink[3], dy + ey1 * PT)]
        out.append((text, s, it, sb, pen, dy))
        pen += advance_mm(text, s, it)
    return out, pen, tuple(ink)


def runs_of(s):
    """The csv's display strings (matplotlib mathtext) as runs: '$\\psi_2$ O-C-CA-N' -> psi (italic), 2 (subscript),
    ' O-C-CA-N'; 'SC1$_\\mathrm{N}$ / SC3$_\\mathrm{N}$' -> SC1, N (subscript), ' / SC3', N (subscript)."""
    runs, pos = [], 0
    for m in re.finditer(r"\$(\\[a-z]+)_(\d)\$|\$_\\mathrm\{([NC])\}\$", s):
        if m.start() > pos:
            runs.append((s[pos:m.start()], "n"))
        if m.group(1):
            runs.append((GREEK[m.group(1)], "it"))
            runs.append((m.group(2), "sub"))
        else:
            runs.append((m.group(3), "sub"))
        pos = m.end()
    if pos < len(s):
        runs.append((s[pos:], "n"))
    if any("$" in t or "\\" in t for t, _ in runs):
        raise ValueError(f"unparsed mathtext in {s!r}")
    return runs


def plain(runs):
    return "".join(t for t, _ in runs)


def pattern(runs):
    """Per character: (italic, subscript)."""
    return [(k == "it", k == "sub") for t, k in runs for _ in t]


def scale_rgb(t, cm):
    """The tables' formula (../../figS9_S10_mi_tables_gradient_10k/make_mi_tables_gradient_10k.py, scale_rgb): RdYlGn_r
    at u = 0.10 + 0.80 t, linear between its anchors, blended with white by f."""
    xs, an, f, _ = cm
    t = np.clip(np.asarray(t, float), 0.0, 1.0)
    u = CMAP_LO + (CMAP_HI - CMAP_LO) * t
    raw = np.stack([np.interp(u, xs, an[:, k]) for k in range(3)], axis=-1)
    return (1.0 - f) * raw + f


def plan(T, size, slack_to_gaps=True):
    """The column grid of the rows in T ({'within': rows, 'cross': rows}; each table is planned on its own rows, the
    other list empty: fix M1). x in mm from the left page edge. Left-aligned columns (A, B, beads) are placed by the
    pen origin; the Reference MI values end at xR with their tabular (unkerned) advance, every glyph at its tabular
    position (tabular_runs), so their decimal points and '±' align, and the header 'Reference MI' ends at xR; tier
    headers and colour-bar ticks are centred on their ink; the tier cells are centred on the column centres c_j (equal
    pitch P) and every number of a column starts at the same x (tabular digits)."""
    allrows = T["within"] + T["cross"]
    if not allrows:
        raise CheckFailed("plan(): no rows")

    def ink(runs):
        return layout_runs(runs, size)

    def col_ext(key, heads):
        items = [ink(r[key]) for r in allrows] + [ink([(h, "n")]) for h in heads]
        return min(i[2][0] for i in items), max(i[2][1] for i in items)

    heads_bead = [BEAD_HEAD[t] for t in TABLES if T[t]]
    eA = col_ext("A", ["Coordinate A"])
    eB = col_ext("B", ["Coordinate B"])
    eD = col_ext("bead", heads_bead)
    refs = [(ink(tabular_runs(plain(r["ref"]), size)), advance_mm(plain(r["ref"]), size, kern=False))
            for r in allrows]
    hd = ink([("Reference MI", "n")])
    refs.append((hd, hd[1]))
    eR = (min(i[2][0] - a for i, a in refs), max(i[2][1] - a for i, a in refs))     # relative to xR
    tab = {round(advance_mm(v, size, kern=False), 9) for r in allrows for v in r["vals"]}
    tab_ref = {round(a, 9) for (_i, a) in refs[:-1]}
    if len(tab) != 1 or len(tab_ref) != 1:
        raise CheckFailed("the tier values / Reference MI strings do not share one tabular width")
    vadv = tab.pop()                                       # tabular advance of every tier value ('0.000')
    vadv_min = min(ink(tabular_runs(v, size))[1] for r in allrows for v in r["vals"])
    content = vadv + TRI_GAP + TRI_W                       # number + gap + triangle (S12); S11 uses the same cells
    wc = content + 2 * PAD
    head1 = []                                             # ink width of the WIDEST line of each tier header (fix
    for h in TIER_HEAD:                                    # S4: the first build measured only the first line)
        head1.append(max(ink(line)[2][1] - ink(line)[2][0] for line in h))
    t50 = ink([("≥50%", "n")])[2]
    t50_half = (t50[1] - t50[0]) / 2

    def positions(g_left, P):
        xA = MARGIN - min(0.0, eA[0])                      # the leftmost ink (an italic descender) at the margin
        xB = xA + eA[1] + g_left - eB[0]
        xD = xB + eB[1] + g_left - eD[0]
        xR = xD + eD[1] + g_left - eR[0]
        c0 = xR + eR[1] + g_left + max(head1[0] / 2, wc / 2)
        c = [c0 + j * P for j in range(4)]
        right = max(c[3] + wc / 2 + t50_half, c[3] + head1[3] / 2) + MARGIN
        return dict(xA=xA, xB=xB, xD=xD, xR=xR, c=c, right=right)

    P0 = max(max((head1[j] + head1[j + 1]) / 2 + GAP_MIN for j in range(3)), wc + GAP_MIN)
    pos0 = positions(GAP_MIN, P0)
    slack = W - pos0["right"]
    g_left, P = GAP_MIN, P0
    if slack_to_gaps and slack > 0:                        # equal share to the 4 left gaps and the 3 pitch gaps
        g_left, P = GAP_MIN + slack / 7, P0 + slack / 7
    pos = positions(g_left, P)
    sub = sub_size(size)
    return dict(size=size, sub=sub, need=pos0["right"], slack=slack, g_left=g_left, P=P, P0=P0, wc=wc,
                content=content, vadv=vadv, vadv_min=vadv_min, head1=head1, eA=eA, eB=eB, eD=eD, eR=eR,
                t50_half=t50_half, **pos)


def own_rows(T, tab):
    """T with only the rows of `tab` (each table is planned on its own rows: fix M1)."""
    return {t: (T[t] if t == tab else []) for t in TABLES}


def choose_size(T, tab):
    TT = own_rows(T, tab)
    say(f"\n== {FIG[tab]} type size: the largest of 9.00 ... 8.50 pt at which {FIG[tab]}, planned on its own rows, "
        f"fits 178 mm with >= 2.0 mm between columns")
    chosen = None
    for s in FS_TRY:
        L = plan(TT, s, slack_to_gaps=False)
        fits = L["need"] <= W + 1e-9
        by_head = L["P0"] > L["wc"] + GAP_MIN + 1e-9
        heads = " / ".join(" + ".join(t for t, _k in line) for line in TIER_HEAD[0])
        say(f"  {s:.2f} pt: needs {L['need']:.2f} mm ({'fits' if fits else 'too wide'}, {W - L['need']:+.2f} mm); "
            f"tier pitch {L['P0']:.2f} mm (set by "
            + (f"the header line: '{heads}' / 'COM-penalty' 2 mm apart" if by_head else "the cells") + "), cells "
            f"{L['wc']:.2f} mm")
        if fits:
            chosen = s
            break
    n9 = plan(TT, 9.0, False)["need"]
    check(chosen is not None and chosen >= FS_FLOOR,
          f"{FIG[tab]}: body / header size {chosen} pt, the largest of the grid that fits its own rows"
          + (f" (9 pt needs {n9:.2f} mm > {W} mm)" if chosen != 9.0 else f" (needs {n9:.2f} mm of {W})")
          + f"; not below {FS_FLOOR} pt")
    return plan(TT, chosen)


def vertical(L, n):
    """y in mm from the top of the page."""
    s = L["size"]
    cap = CAP * s * PT
    desc = max(-layout_runs(h, s)[2][2] for hh in TIER_HEAD for h in hh)     # header descenders ('p', 'y')
    lw_r, lw_m = LW_RULE * PT, LW_MID * PT
    y_top = MARGIN + lw_r / 2
    b1 = y_top + lw_r / 2 + HEAD_TOP + cap
    b2 = b1 + HEAD_PITCH * s * PT
    y_mid = b2 + desc + HEAD_BOT + lw_m / 2
    hc = cap + 2 * PAD
    rh = hc + ROW_GAP
    c_top = y_mid + lw_m / 2 + RULE_CELL
    yc = [c_top + hc / 2 + r * rh for r in range(n)]
    y_bot = yc[-1] + hc / 2 + RULE_CELL + lw_r / 2
    yb0 = y_bot + lw_r / 2 + BAR_GAP
    yb1 = yb0 + BAR_H
    if OPT["bare_bar"]:                                    # the first build: labels' cap height TICK_GAP below the bar
        tick_base = yb1 + TICK_GAP + cap
    else:                                                  # fix S3: tick marks CB_TICK_LEN below the bar's edge, the
        tick_base = yb1 + (CB_TICK_LEN + CB_TICK_PAD) * PT + cap     # labels' cap height CB_TICK_PAD below their ends
    tick_desc = max(-layout_runs([(lab, "n")], s)[2][2] for _v, lab in CB_TICKS)
    h_raw = tick_base + tick_desc + MARGIN
    npx = math.ceil(h_raw / 25.4 * DPI_PNG - 1e-9)
    H = (npx + 0.25) * 25.4 / DPI_PNG                      # PNG: exactly npx rows (int(H x 600 / 25.4)); Ghostscript
    #                                                        rounds npx + 0.25 to npx rows too (npx + 0.5 rounded either
    #                                                        way with float noise: a 1-row offset PNG vs PDF raster)
    return dict(cap=cap, y_top=y_top, b1=b1, b2=b2, y_mid=y_mid, hc=hc, rh=rh, yc=yc, y_bot=y_bot, yb0=yb0, yb1=yb1,
                tick_base=tick_base, H=H, H_raw=h_raw)


def draw_table(tab, body, L, cbv):
    V = vertical(L, len(body))
    H = V["H"]
    s = L["size"]
    fig = plt.figure(figsize=(W / 25.4, H / 25.4))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.axis("off")
    reg = dict(items=[], cells=[], tris=[], rules=[], bar=None, V=V, H=H)

    def put(x, ybase, runs, color, align, role, row=None, col=None, line=None):
        """align: 'left' (pen origin at x), 'right' (pen end at x), 'right_tab' (tabular, unkerned advance ends at x:
        numbers), 'center_ink' (ink centred on x)."""
        placed, adv, (ix0, ix1, iy0, iy1) = layout_runs(runs, s)
        x0 = {"left": x, "right": x - adv, "center_ink": x - 0.5 * (ix0 + ix1),
              "right_tab": x - (advance_mm(plain(runs), s, kern=False) if align == "right_tab" else 0.0)}[align]
        arts = []
        for text, sz, it, sb, dx, dy in placed:
            arts.append(ax.text(x0 + dx, ybase - dy, text, fontsize=sz, fontstyle="italic" if it else "normal",
                                color=color, ha="left", va="baseline"))
        it_ = dict(role=role, row=row, col=col, line=line, text=plain(runs), runs=runs, pattern=pattern(runs),
                   color=color, artists=arts, x_pen=x0, base=ybase, adv=adv,
                   ink=(x0 + ix0, x0 + ix1, ybase - iy1, ybase - iy0),          # x0, x1, top, bottom (mm)
                   placed=[(t_, sz, it, sb, x0 + dx, ybase - dy) for t_, sz, it, sb, dx, dy in placed])
        reg["items"].append(it_)
        return it_

    for y, lw in ((V["y_top"], LW_RULE), (V["y_mid"], LW_MID), (V["y_bot"], LW_RULE)):
        ln = ax.plot([MARGIN, W - MARGIN], [y, y], color=RULE, lw=lw, solid_capstyle="butt")[0]
        reg["rules"].append(dict(y=y, lw=lw, x0=MARGIN, x1=W - MARGIN, artist=ln))
    # header
    put(L["xA"], V["b1"], [("Coordinate A", "n")], BLACK, "left", "header", col="A", line=0)
    put(L["xB"], V["b1"], [("Coordinate B", "n")], BLACK, "left", "header", col="B", line=0)
    put(L["xD"], V["b1"], [(BEAD_HEAD[tab], "n")], BLACK, "left", "header", col="bead", line=0)
    put(L["xR"], V["b1"], [("Reference MI", "n")], BLACK, "right", "header", col="ref", line=0)
    for j, h in enumerate(TIER_HEAD):
        for k, line in enumerate(h):
            put(L["c"][j], (V["b1"], V["b2"])[k], line, BLACK, "center_ink", "header", col=f"T{j}", line=k)
    # rows
    wc, hc = L["wc"], V["hc"]
    content = L["content"] if ARROWS[tab] else L["vadv"]
    for r, row in enumerate(body):
        yc = V["yc"][r]
        yb = yc + V["cap"] / 2                             # baseline: the digits' cap height centred in the cell
        put(L["xA"], yb, row["A"], BLACK, "left", "A", row=r)
        put(L["xB"], yb, row["B"], BLACK, "left", "B", row=r)
        put(L["xD"], yb, row["bead"], MID, "left", "bead", row=r)
        put(L["xR"], yb, tabular_runs(plain(row["ref"]), s), BLACK, "right_tab", "ref", row=r)
        for j in range(4):
            c = L["c"][j]
            rect = (c - wc / 2, c + wc / 2, yc - hc / 2, yc + hc / 2)
            p = ax.add_patch(Rectangle((rect[0], rect[2]), wc, hc, facecolor=row["fills"][j]["rgb"],
                                       edgecolor="none", linewidth=0, zorder=0))
            reg["cells"].append(dict(row=r, col=j, rect=rect, rgb=row["fills"][j]["rgb"], hex=row["fills"][j]["hex"],
                                     artist=p))
            x0 = c - content / 2                           # the number's pen start: the same in every cell of a column
            put(x0, yb, tabular_runs(row["vals"][j], s), INK, "left", "value", row=r, col=j)
            if ARROWS[tab] and row["arrows"][j]:
                tx = x0 + L["vadv"] + TRI_GAP
                th = TRI_W * math.sqrt(3) / 2
                if row["arrows"][j] == "down":
                    pts = [(tx, yc - th / 2), (tx + TRI_W, yc - th / 2), (tx + TRI_W / 2, yc + th / 2)]
                else:
                    pts = [(tx, yc + th / 2), (tx + TRI_W, yc + th / 2), (tx + TRI_W / 2, yc - th / 2)]
                tp = ax.add_patch(Polygon(pts, closed=True, facecolor=MID, edgecolor="none", linewidth=0, zorder=1))
                reg["tris"].append(dict(row=r, col=j, dir=row["arrows"][j], pts=pts, artist=tp,
                                        box=(tx, tx + TRI_W, yc - th / 2, yc + th / 2)))
    # colour bar
    tv, vrgb, _k8 = cbv
    xl, xr = L["c"][0] - wc / 2, L["c"][3] + wc / 2
    X = np.vstack([xl + tv * (xr - xl)] * 2)
    Y = np.vstack([np.full(len(tv), V["yb0"]), np.full(len(tv), V["yb1"])])
    rgba = np.column_stack([np.vstack([vrgb] * 2), np.ones(2 * len(tv))])
    qm = QuadMesh(np.dstack([X, Y]), shading="gouraud", facecolors=rgba, edgecolors="none")
    ax.add_collection(qm, autolim=False)
    reg["bar"] = dict(rect=(xl, xr, V["yb0"], V["yb1"]), artist=qm, frame=None)
    reg["cb_ticks"] = []
    if not OPT["bare_bar"]:                                # fix S3: boxed like S10's axes / the rebuilt S9's colour bar
        hw = BAR_FRAME_LW * PT / 2
        fr = ax.add_patch(Rectangle((xl, V["yb0"]), xr - xl, V["yb1"] - V["yb0"], fill=False, edgecolor=FRAME,
                                    linewidth=BAR_FRAME_LW, joinstyle="miter", zorder=3))
        reg["bar"]["frame"] = dict(rect=(xl, xr, V["yb0"], V["yb1"]), lw=BAR_FRAME_LW, artist=fr,
                                   outer=(xl - hw, xr + hw, V["yb0"] - hw, V["yb1"] + hw))
        for v, lab in CB_TICKS:                            # outward, from the bar's lower edge (as matplotlib's ticks)
            x = xl + v / VMAX_REL * (xr - xl)
            y0, y1 = V["yb1"], V["yb1"] + CB_TICK_LEN * PT
            ln = ax.plot([x, x], [y0, y1], color=FRAME, lw=CB_TICK_W, solid_capstyle="butt", zorder=3)[0]
            reg["cb_ticks"].append(dict(label=lab, x=x, y0=y0, y1=y1, lw=CB_TICK_W, artist=ln,
                                        box=(x - CB_TICK_W * PT / 2, x + CB_TICK_W * PT / 2, y0, y1)))
    for v, lab in CB_TICKS:
        put(xl + v / VMAX_REL * (xr - xl), V["tick_base"], [(lab, "n")], INK, "center_ink", "cb_tick", col=lab)
    put(L["xR"], (V["yb0"] + V["yb1"]) / 2 + V["cap"] / 2, CB_LABEL, INK, "right", "cb_label")
    return fig, reg



def load_colormap():
    """Continuous ColorBrewer RdYlGn_r blended with 44% white."""
    xs = np.linspace(0, 1, 11)

    anchors = np.array([
        hex2rgb(h)
        for h in reversed(BREWER_RDYLGN)
    ])

    return xs, anchors, 0.44, None


def colorbar_vertices(cm):
    """Colors for the continuous Gouraud-shaded colorbar."""
    tv = np.linspace(0, 1, 9)
    k8 = np.round(scale_rgb(tv, cm) * 255)

    return (
        tv,
        np.minimum((k8 + 0.25) / 255, 1.0),
        k8.astype(int),
    )


def bead_runs(text):
    """Convert bead names into text and subscript runs."""
    parts = re.split(r"\$_([nNcC])\$", text)

    return [
        (part.upper(), "sub") if i % 2 else (part, "n")
        for i, part in enumerate(parts)
        if part
    ]


def load_tables(cm):
    """Convert calculated MI values into table cells."""
    tables = {}

    for tab in TABLES:
        path = OUT / f"{tab}_bead.csv"

        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))

        body = []

        for row in rows:
            ref = float(row["ref_mi"])
            sigma = float(row["ref_sigma"])

            vals, fills, arrows = [], [], []

            for tier in TIER_KEYS:
                value = float(row[f"{tier}_mi"])

                relative = abs(value - ref) / ref
                t = min(relative / VMAX_REL, 1.0)

                rgb = scale_rgb(t, cm)

                vals.append(f"{value:.3f}")

                fills.append({
                    "rgb": tuple(float(v) for v in rgb),
                    "hex": rgb2hex(rgb),
                    "t": t,
                })

                direction = ""

                if value < ref - 1.96 * sigma:
                    direction = "down"
                elif value > ref + 1.96 * sigma:
                    direction = "up"

                arrows.append(direction)

            body.append({
                "row": int(row["row"]),
                "A": runs_of(row["coord_A_display"]),
                "B": runs_of(row["coord_B_display"]),
                "bead": bead_runs(row["beads_display"]),
                "ref": [(f"{ref:.3f} ± {sigma:.3f}", "n")],
                "vals": vals,
                "fills": fills,
                "arrows": arrows,
            })

        tables[tab] = body

    return tables


def main():
    style.apply()
    style.use_arial(math=False)

    plt.rcParams.update({
        "savefig.bbox": "standard",
        "savefig.pad_inches": 0.0,
        "path.simplify": False,
        "pdf.fonttype": 42,
        "svg.fonttype": "none",
    })

    cm = load_colormap()
    tables = load_tables(cm)
    cbv = colorbar_vertices(cm)

    for tab in TABLES:
        layout = choose_size(tables, tab)

        fig, registry = draw_table(
            tab, tables[tab], layout, cbv
        )

        stem = OUT / STEM[tab]

        fig.savefig(
            stem.with_suffix(".pdf"),
            metadata={"CreationDate": None}
        )

        fig.savefig(stem.with_suffix(".png"), dpi=DPI_PNG)

        print(f"{FIG[tab]}: {W} x {registry['H']:.2f} mm")
        print(f"Font size: {layout['size']} pt")
        print(f"Saved {stem}.pdf")

        plt.close(fig)


if __name__ == "__main__":
    main()
