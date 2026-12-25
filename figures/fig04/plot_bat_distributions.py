#!/usr/bin/env python3
"""
Compare reference and predicted BAT coordinate distributions
for teacher-forced backmapping.

Distributions are grouped into external coordinates, bond lengths,
bond angles and torsions. Angular coordinates are displayed in degrees.

Histograms use 40 bins by default. Jensen-Shannon distances are
calculated independently using 80 bins.

Generate Figure 4 with

    python -m figures.fig04.plot_bat_distributions --no-jsd --bbn-inset
"""
import argparse
import os
import csv
import re
import sys
from itertools import combinations
from pathlib import Path


import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.text import Text  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

from figures import plot_style as ns
from figures.fig04.bat_utils import (
    _wrap_torsions,
    bat_label_variants,
    load_arrays,
    js_distance_clipped,
    panel_range,
    circ_center,
    dof_list,
    rows_of,
)

# Input and output directories
ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

HERE = ROOT / "outputs" / "fig04"
HERE.mkdir(parents=True, exist_ok=True)

SAMPLES = ROOT / "outputs" / "fig03" / "predictions"
MODELS = DATA / "models" / "june9_26"

NPZ = SAMPLES / "BB_n_BAT_samples_targets.npz"
BAT = MODELS / "BB_n_bat_object.pkl"

# Permutation statistics for the optional JSD panel
CHECKS = DATA / "analysis" / "fig04" / "checks"

NULL_CSV = CHECKS / "fig04_null_20k.csv"

# --bead, per decoder:
#   bat     the BAT object whose labels the SI pages use (SC2 and SC3 pool both residues and are
#           labelled from residue 1's);
#   ncols   the grid's columns (the SI pages' --ncols: the bead's longest row);
#   head    the inset's heading (name, subscript);
#   render  the bead's render in ../fig_bead_fragments (BB_N's is in ../fig_bbn_fragment);
#   split   BB_C: the torsions take two rows, the 4 primary torsions and the 3 offsets. In one 7-column
#           row the last title, "ΔOXT–C–CA–HA" (25.1 mm), would end 3.3 mm beyond the page (3.9 mm
#           past its 0.6-mm margin);
#   inset   the row whose empty columns hold the inset: the Bonds row, or for BB_C the first torsion
#           row, whose empty columns with the offsets' below them are the figure's largest free block.
BEADS = {"BB_n": dict(bat="BB_n", ncols=6, head=("BB", "N"), render=None, split=False, inset="bond"),
         "BB_c": dict(bat="BB_c", ncols=7, head=("BB", "C"), render="bb_c", split=True, inset="torsion"),
         "SC1_n": dict(bat="SC1_n", ncols=6, head=("SC1", "N"), render="sc1_n", split=False, inset="bond"),
         "SC1_c": dict(bat="SC1_c", ncols=6, head=("SC1", "C"), render="sc1_c", split=False, inset="bond"),
         "SC2": dict(bat="SC2_n", ncols=4, head=("SC2", ""), render="sc2", split=False, inset="bond"),
         "SC3": dict(bat="SC3_n", ncols=4, head=("SC3", ""), render="sc3", split=False, inset="bond")}

W = 178.0                                        # mm: two journal columns (7.0 in)
PT = 25.4 / 72
INK = "black"
C_MD, C_FLOW = ns.BLUE, ns.VERMILLION            # published colours (#3B6FB0, #D55E00)
MD_ALPHA = 0.45      # fill flattened onto white (published 0.28 plus a blue outline; no outline here)
C_FLOOR, C_STICK, C_DOT = "#d9d9d9", "#8c8c8c", "#3d3d3d"     # C_DOT: the --no-floor dots
S = dict(tick=8.0, title=9.0, sub=9.0, cls=10.0, legend=9.0, blab=8.5, bx=9.0, key=9.0,
         letter=10.0, med=8.0, ylab=9.0)
YLAB = "Density"                                 # --no-jsd: y-axis label of each row (units in the caption)
LW = dict(frame=1.0, tick=0.8, ticklen=2.5, tickpad=1.5, flow=1.0, stick=0.8)
DOT_MS, OPEN_MEW = 3.4, 0.75     # pt: dot diameter; edge of the open dots (outer diameter DOT_MS)
BAR = 0.62                       # grey bar height, as a fraction of the (b) row pitch
CLEAR = 0.5                      # mm: least gap between a bar or dot and the inner edge of a frame
CAP = 0.716                      # Arial cap height (em): swatches are centred on the capitals
KEY = "Ideal decoder, 95%"
HOLM_ALPHA = 0.05
MIN_PT = 7.5
JS_BINS = 80                                     # the published JS-distance bins
DEG = 180.0 / np.pi
CLASS_TITLE = {"external": "External", "bond": "Bonds", "angle": "Angles", "torsion": "Torsions"}
SUBLABEL = {"trans": "Root position (Å)", "extrot": "Root orientation (°)",
            "bond": "Bond length (Å)", "angle": "Bond angle (°)",
            "primary": "Torsion (°)", "offset": "Offset from primary torsion (°)"}
NCOLS = 6
B_W = 25.0                                       # mm: panel (b) plot width


def on_white(c, alpha):
    rgb = np.array(matplotlib.colors.to_rgb(c))
    return tuple(alpha * rgb + (1 - alpha))


def text_mm(s, size):
    fp = FontProperties(family=plt.rcParams["font.family"], size=size)
    return TextPath((0, 0), s, prop=fp).get_extents().width / 72 * 25.4


def fmt(v, dec):
    return f"{v + 0.0:.{dec}f}".replace("-", "−")


def load_null():
    """{BAT label: row of fig04_null_20k.csv} (20,000 permutations, Holm-adjusted p)."""
    if not NULL_CSV.exists():
        raise SystemExit(f"{NULL_CSV.name} missing: run compute_fig04_null.py first")
    out = {}
    with open(NULL_CSV) as f:
        for r in csv.DictReader(f):
            out[r["label"]] = dict(js=float(r["js"]), null_median=float(r["null_median"]),
                                   null_p95=float(r["null_p95"]), p_perm=float(r["p_perm"]),
                                   p_holm=float(r["p_holm"]), sig_holm=r["sig_holm"] == "True")
    if any((v["p_holm"] < HOLM_ALPHA) != v["sig_holm"] for v in out.values()):
        raise SystemExit(f"{NULL_CSV.name}: sig_holm disagrees with p_holm < {HOLM_ALPHA}")
    return out


def panel(md, fl, d, nbins):
    """(JSD as published, display bin edges, MD and flow densities, flow fraction not drawn)."""
    k = d["kind"]
    tors = k in ("primary", "offset")
    if tors:
        md, fl = _wrap_torsions(md), _wrap_torsions(fl)
        jbins = np.linspace(-np.pi, np.pi, JS_BINS + 1)
    else:
        jbins = np.linspace(*panel_range(md, fl, k), JS_BINS + 1)
    jsd = js_distance_clipped(md, fl, jbins, periodic=tors)
    # display only (make_fig04_nature.panel_data, with its own bin count)
    if k == "offset":
        md, mu = circ_center(md)
        fl = _wrap_torsions(fl - mu) + mu
        lo, hi = panel_range(md, fl, "angle")
    elif k == "primary":
        e180 = np.mean(np.abs(np.abs(md) - np.pi) < np.radians(15))
        e0 = np.mean(np.abs(md) < np.radians(15))
        d["win"] = "0-360" if e180 > e0 else "pm180"
        if d["win"] == "0-360":
            md, fl = np.mod(md, 2 * np.pi), np.mod(fl, 2 * np.pi)
            lo, hi = 0.0, 2 * np.pi
        else:
            lo, hi = -np.pi, np.pi
    elif k == "extrot" and d["name"] == "θ":
        md, fl = np.clip(md, 0, np.pi), np.clip(fl, 0, np.pi)
        lo, hi = 0.0, np.pi
    elif k == "extrot":
        lo, hi = -np.pi, np.pi
    else:
        lo, hi = jbins[0], jbins[-1]
    bins = np.linspace(lo, hi, nbins + 1)
    w = bins[1] - bins[0]
    n_md, n_fl = np.histogram(md, bins)[0], np.histogram(fl, bins)[0]
    out = 1.0 - n_fl.sum() / fl.size
    scale = DEG if k in ("extrot", "angle", "primary", "offset") else 1.0
    return jsd, bins * scale, n_md / (md.size * w), n_fl / (fl.size * w), out


REACH, LABEL_GAP = 1.4, 1.2     # mm a label may reach past the frame; min gap between labels
ANGULAR = ("extrot", "angle", "primary", "offset")   # drawn in degrees
BBN_DIR = DATA / "analysis" / "fig04"
BEAD_DIR = HERE.parent / "fig_bead_fragments"       # the VMD renders of the other beads (make_fig_bead.py)
INSET_LABEL = "bbn_inset"                           # the inset's axes: its atom labels may sit inside it
S_ATOM, S_SUBSCRIPT = 8.0, 7.5                      # pt: atom labels of the inset; the N of BB_N
HEAD_GAP = 2.0                                      # mm from the inset's box to its heading on the right
INSET_SCALE = 0.85                                  # the inset's height: this share of the free band
                                                    # (requested: "zoom out a little bit the bbn beads")
YTL_CLEAR = 1.2                 # mm (--no-jsd): y tick labels clear of the y label / last frame
MAX_TITLE_SHIFT = 0.5           # mm (--bead): a title may move this far off its panel's centre for LABEL_GAP
PAGE_MARGIN = 0.6               # mm (--bead): a sub-label ends at least this far inside the page


def advance_mm(s, size, weight="normal"):
    """Pen advance of s in mm (glyph advances plus kerning): where text that follows it starts."""
    from matplotlib import font_manager
    from matplotlib.ft2font import FT2Font, Kerning
    fp = FontProperties(family=plt.rcParams["font.family"], size=size, weight=weight)
    font = FT2Font(font_manager.findfont(fp))
    font.set_size(size, 72)
    adv, prev = 0.0, None
    for ch in s:
        gi = font.get_char_index(ord(ch))
        if prev is not None:
            adv += font.get_kerning(prev, gi, Kerning.DEFAULT) / 64.0
        adv += font.load_char(ord(ch)).linearHoriAdvance / 65536.0
        prev = gi
    return adv * PT


def bbn_inset(L, box, cx):
    """--bbn-inset: the BB_N inset (bead_inset for BB_n)."""
    return bead_inset(L, box, cx, "BB_n")


def bead_inset(L, box, cx, bead, max_mm_per_A=None):
    """--bbn-inset / --inset: the VMD render of the bead (BB_N: ../fig_bbn_fragment, render/bbn.png;
    the others: ../fig_bead_fragments, render/<bead>.png; each with its silhouette, downsampled 2x
    as there) in the box (x0, y_top, x1, y_bottom; mm from the top left), INSET_SCALE of the largest
    that fits with its atom labels and, on its right, the heading "<bead> bead" (HEAD_GAP mm from
    the inset's box, its capitals centred on the inset's height); the inset and its heading are
    centred together on cx. With max_mm_per_A the molecule is drawn at no larger a scale (mm per A).
    The atom labels are vector text (Arial S_ATOM pt) placed by the bead figure's own place_labels
    (make_fig_bbn's for BB_N, make_fig_bead's for the others) at the inset's printed scale. Returns
    the inset's facts."""
    from PIL import Image
    if bead == "BB_n":
        from figures.fig04 import inset_utils as mb
        rdir, stem = BBN_DIR / "render", "bbn"
    else:
        sys.path.insert(0, str(BEAD_DIR))
        import make_fig_bead as mb               # place_labels (with the bead's bonds)
        rdir, stem = BEAD_DIR / "render", BEADS[bead]["render"]
    g = np.load(rdir / f"{stem}_geometry.npz")
    big = Image.open(rdir / f"{stem}.png").convert("RGB")
    rgb = np.asarray(big.resize((big.width // 2, big.height // 2), Image.LANCZOS)).astype(float) / 255
    mbig = Image.open(rdir / f"{stem}_mask.png").convert("L")
    mask = np.asarray(mbig.resize((mbig.width // 2, mbig.height // 2), Image.LANCZOS)) < 200
    if not np.array_equal(mask, g["mask"]):
        raise SystemExit(f"the {bead} render and its geometry file disagree: rerun {rdir.parent.name}/run.sh")
    cen = {str(n): c for n, c in zip(g["names"], g["centres"])}
    if bead == "BB_n":
        place = lambda m, c, p: mb.place_labels(m, c, p, S_ATOM)        # noqa: E731
    else:
        names, bonds = [str(n) for n in g["names"]], [tuple(str(a) for a in b) for b in g["bonds"]]
        place = lambda m, c, p: mb.place_labels(m, c, p, S_ATOM, names, bonds)   # noqa: E731
    rr, cc = np.nonzero(mask)
    mol_px = cc.max() - cc.min() + 1
    # heading "<bead> bead": the subscript (N or C) lowered at S_SUBSCRIPT; its width is kept free on
    # the right
    name, sub = BEADS[bead]["head"]
    parts = [(name, S["title"], 0.0)] + ([(sub, S_SUBSCRIPT, 0.22 * S["title"] * PT)] if sub else []) \
        + [(" bead", S["title"], 0.0)]
    head_w = sum(advance_mm(t, sz) for t, sz, _d in parts)
    avail_w, avail_h = box[2] - box[0] - HEAD_GAP - head_w, box[3] - box[1]
    fit_h = INSET_SCALE * avail_h                # a little smaller than the band allows
    w_mm, pad = min(avail_w, 40.0), 0.3
    if max_mm_per_A is not None:                 # never at a larger scale than max_mm_per_A
        w_mm = min(w_mm, mol_px / float(g["px_per_A"]) * max_mm_per_A)
    for _ in range(40):                          # shrink until molecule + labels fit the box
        px_mm = mol_px / w_mm
        lab = place(mask, cen, px_mm)
        x0, x1, y0, y1 = cc.min(), cc.max(), rr.min(), rr.max()
        for b in lab.values():
            x0, x1 = min(x0, b["centre"][0] - b["w"] / 2), max(x1, b["centre"][0] + b["w"] / 2)
            y0, y1 = min(y0, b["centre"][1] - b["h"] / 2), max(y1, b["centre"][1] + b["h"] / 2)
        bw, bh = (x1 - x0) / px_mm + 2 * pad, (y1 - y0) / px_mm + 2 * pad
        if bw <= avail_w + 1e-9 and bh <= fit_h + 1e-9:
            break
        w_mm *= 0.995 * min(avail_w / bw, fit_h / bh)
    else:
        raise SystemExit(f"the {bead} inset does not fit its box")
    x0, y0 = int(np.floor(x0 - pad * px_mm)), int(np.floor(y0 - pad * px_mm))
    x1, y1 = int(np.ceil(x1 + pad * px_mm)), int(np.ceil(y1 + pad * px_mm))
    wi, hi = (x1 - x0) / px_mm, (y1 - y0) / px_mm
    group = wi + HEAD_GAP + head_w               # the inset and its heading, centred together
    left = min(max(cx - group / 2, box[0]), box[2] - group)
    top = box[1] + (avail_h - hi) / 2
    ax = L.axes(left, top, wi, hi)
    ax.set_label(INSET_LABEL)
    ax.imshow(rgb[y0:y1, x0:x1], interpolation="none", extent=(x0, x1, y1, y0))
    ax.set_xlim(x0, x1)
    ax.set_ylim(y1, y0)
    ax.axis("off")
    for n, b in lab.items():
        ax.text(b["origin"][0], b["origin"][1], n, fontsize=S_ATOM, ha="left", va="baseline", color=INK)
    # the heading, right of the inset: pen HEAD_GAP mm from the inset's box, the capitals of the
    # name ("BB", "SC1", ...) and "bead" centred on the inset's height
    hx, hb = left + wi + HEAD_GAP, top + hi / 2 + 0.5 * CAP * S["title"] * PT
    for t, sz, drop in parts:
        L.text(hx, hb + drop, t, fontsize=sz, ha="left", va="baseline", color=INK)
        hx += advance_mm(t, sz)
    return dict(ax=ax, left=left, top=top, w=wi, h=hi, mol_w=w_mm, px_mm=px_mm, crop=(x0, y0, x1, y1),
                labels=lab, cen=cen, head=(left + wi + HEAD_GAP, hb, head_w), parts=[t for t, _s, _d in parts],
                mm_per_A=float(g["px_per_A"]) / px_mm, capped=max_mm_per_A is not None
                and float(g["px_per_A"]) / px_mm > max_mm_per_A * (1 - 1e-9), box=box, fit_h=fit_h, avail_w=avail_w)


def y_ticks(top, panel_h):
    """--no-jsd y ticks for a panel whose y axis runs from 0 to top (panel_h mm high): 0 and the
    multiples of the largest step in {1, 2, 5} x 10^k that lie below the frame's top less the
    room a label needs above its tick (half its height + 0.2 mm), so no label reaches above the
    frame - two ticks here (the user kept this look over a review's three-to-five). One tolerance
    throughout, so a usable top just below a power of ten cannot add a tick. Returns (ticks,
    labels): the step's decimals, "0" for zero."""
    tol = 1e-9
    u = top * (1.0 - (0.5 * S["tick"] * PT + 0.2) / panel_h) * (1 + tol)
    k = int(np.floor(np.log10(u)))
    step = max(m * 10.0 ** e for e in (k - 1, k) for m in (1, 2, 5) if m * 10.0 ** e <= u)
    dec = max(0, -int(np.floor(np.log10(step) + tol)))
    ticks = np.array([round(i * step, dec + 2) for i in range(int(np.floor(u / step)) + 1)])
    return ticks, ["0" if v == 0 else fmt(v, dec) for v in ticks]


def label_span(v, dec, lo, hi, pw):
    x = (v - lo) / (hi - lo) * pw
    w = text_mm(fmt(v, dec), S["tick"])
    return x - w / 2, x + w / 2


def fits(t, dec, lo, hi, pw):
    """Centred labels at t fit side by side, none reaching more than REACH mm past the frame
    (into the gap between panels, which is wider than twice that)."""
    sp = [label_span(v, dec, lo, hi, pw) for v in t]
    if any(a < -REACH or b > pw + REACH for a, b in sp):
        return False
    return all(sp[i + 1][0] - sp[i][1] >= LABEL_GAP for i in range(len(sp) - 1))


# tick steps, roundest first, per kind (data units: A for bonds and positions, degrees else);
# steps of 20 deg and more may start on any multiple of 10 (90, 110, ...; -140, -110, ...)
STEPS = {"angle": (10, 20, 50, 30, 25, 15, 40, 45, 60, 90),
         "offset": (10, 20, 50, 30, 25, 15, 40, 45, 60, 90),
         "bond": (0.1, 0.2, 0.05, 0.25, 0.5), "trans": (1.0, 0.5, 2.0)}


def decimals(st):
    return 2 if st in (0.25, 0.05) else (1 if st < 1 else 0)


def choose_ticks(lo, hi, pw, steps):
    """The roundest step giving 2-4 labels that fit. For each step and start, ticks whose label
    would reach too far past a frame are dropped first; among the starts of the chosen step the
    one with the most labels, then the most central, wins. A centre tick if nothing fits."""
    for st in steps:
        dec = decimals(st)
        phases = np.arange(0, st, 10) if (st >= 20 and st % 10 == 0) else (0.0,)
        best = None
        for ph in phases:
            t = np.arange(np.ceil((lo - ph) / st - 1e-9) * st + ph, hi + 1e-9, st)
            t = [v for v in t if lo + 1e-9 < v < hi - 1e-9]
            t = np.array([v for v in t if label_span(v, dec, lo, hi, pw)[0] >= -REACH
                          and label_span(v, dec, lo, hi, pw)[1] <= pw + REACH])
            if 2 <= len(t) <= 4 and fits(t, dec, lo, hi, pw):
                key = (len(t), -abs(t.mean() - 0.5 * (lo + hi)))
                if best is None or key > best[0]:
                    best = (key, t)
        if best is not None:
            return best[1], dec
    st = steps[0]
    return np.array([np.round(0.5 * (lo + hi) / st) * st]), decimals(st)


def set_ticks(ax, d, lo, hi, pw):
    k = d["kind"]
    edge, minor = False, []
    if k == "primary":
        t, dec, edge = ([0, 180, 360] if d.get("win") == "0-360" else [-180, 0, 180]), 0, True
        wl = [text_mm(fmt(v, 0), S["tick"]) for v in t]  # edge labels pulled inside, the middle centred
        if min(pw / 2 - wl[1] / 2 - wl[0], pw - wl[2] - (pw / 2 + wl[1] / 2)) < LABEL_GAP:
            t, minor = [t[0], t[2]], [float(t[1])]       # too narrow for three (BB_C): as phi and omega
    elif k == "extrot" and d["name"] == "θ":
        t, dec, edge = [0, 90, 180], 0, True
    elif k == "extrot":                          # -180 and 180 on the frames, 0 unlabelled
        t, dec, edge, minor = [-180, 180], 0, True, [0.0]
    else:
        t, dec = choose_ticks(lo, hi, pw, STEPS[k])
    t = np.round(np.asarray(t, float), dec) + 0.0
    ax.xaxis.set_major_locator(FixedLocator(t))
    ax.set_xticklabels([fmt(v, dec) for v in t])
    ax.xaxis.set_minor_locator(FixedLocator(minor) if minor else NullLocator())
    ax.tick_params(axis="x", which="minor", length=LW["ticklen"], width=LW["tick"],
                   direction="out", colors=INK)
    if edge:                                     # labels on the frame edges are pulled inside
        for v, lab in zip(t, ax.get_xticklabels()):
            if np.isclose(v, lo):
                lab.set_ha("left")
            elif np.isclose(v, hi):
                lab.set_ha("right")


class MM:
    def __init__(self, h):
        self.h = h
        self.fig = plt.figure(figsize=(W / 25.4, h / 25.4))

    def axes(self, x, y_top, w, h):
        return self.fig.add_axes([x / W, (self.h - y_top - h) / self.h, w / W, h / self.h])

    def text(self, x, y, s, **kw):              # y = baseline (or centre), from the top
        return self.fig.text(x / W, 1 - y / self.h, s, **kw)


def frame(ax):
    ax.patch.set_visible(False)                 # white on white; keeps alpha states out of the PDF
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(LW["frame"])
        s.set_color(INK)
        s.set_zorder(5)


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
    inside = []                                  # no text inside any panel (the inset is no panel)
    for t in fig.findobj(Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        tb = t.get_window_extent(rend)
        for a in fig.axes:
            if a.get_label() == INSET_LABEL:
                continue
            ab = a.get_window_extent(rend)
            if tb.x1 > ab.x0 + 1 and tb.x0 < ab.x1 - 1 and tb.y1 > ab.y0 + 1 and tb.y0 < ab.y1 - 1:
                inside.append(t.get_text())
    if inside:
        raise SystemExit(f"text inside a panel: {inside[:6]}")
    return len(boxes)


def check_type(fig):
    sizes = sorted((t.get_fontsize(), t.get_text()) for t in fig.findobj(Text)
                   if t.get_visible() and t.get_text().strip())
    if any("$" in s for _, s in sizes):
        raise SystemExit("mathtext found: its scripts would print below the stated sizes")
    bad = [s for s in sizes if s[0] < MIN_PT - 1e-9]
    if bad:
        raise SystemExit(f"below the {MIN_PT} pt floor: {bad}")
    return sizes[0][0]


def compute(nbins, bead="BB_n", need_null=False):
    """
    Calculate reference and predicted BAT distributions and
    Jensen-Shannon distances for each degree of freedom.
    """
    npz = SAMPLES / f"{bead}_BAT_samples_targets.npz"
    bat = MODELS / f"{BEADS[bead]['bat']}_bat_object.pkl"

    samples, targets, *_ = load_arrays(str(npz))

    labels, tag = bat_label_variants(str(bat))[samples.shape[1]]
    dofs = dof_list(labels, str(bat))

    null = load_null() if need_null and bead == "BB_n" else None

    for d in dofs:
        md = targets[:, d["col"]].astype(float)
        fl = samples[:, d["col"]].astype(float)

        d["jsd"], d["bins"], d["h_md"], d["h_fl"], d["out"] = panel(
            md, fl, d, nbins
        )

        d["label"] = labels[d["col"]]

        if null is not None:
            r = null[d["label"]]
            d["null_med"] = r["null_median"]
            d["null_p95"] = r["null_p95"]
            d["p_perm"] = r["p_perm"]
            d["p_holm"] = r["p_holm"]
            d["sig"] = r["sig_holm"]

    return dofs, samples.shape[0], tag


def check_marks(ys, vals, p95, floor, hb, rd, b_top, b_bot, xmax):
    """Every bar and dot of (b) at least CLEAR mm inside the frame (inner edge of the 1-pt line);
    the bars start on the left frame (x = 0, the axis origin). Returns the smallest gap (mm)."""
    edge = 0.5 * LW["frame"] * PT
    x = lambda v: np.asarray(v) / xmax * B_W                       # noqa: E731  data -> mm
    gaps = {"dot top": (ys - rd).min() - (b_top + edge), "dot bottom": (b_bot - edge) - (ys + rd).max(),
            "dot right": (B_W - edge) - (x(vals) + rd).max(), "dot left": (x(vals) - rd).min() - edge}
    if floor:
        gaps.update({"bar top": (ys - hb).min() - (b_top + edge), "bar bottom": (b_bot - edge) - (ys + hb).max(),
                     "bar right": (B_W - edge) - x(p95).max()})
    bad = {k: round(v, 3) for k, v in gaps.items() if v < CLEAR - 1e-9}
    if bad:
        raise SystemExit(f"panel (b): marks closer than {CLEAR} mm to the frame: {bad}")
    return min(gaps.values())


def title_centres(names, centres):
    """The titles' x centres (mm): on their panels' centres, unless two neighbours' ink would come
    closer than LABEL_GAP or a title would reach within PAGE_MARGIN of the page's edge. Then the
    titles move just enough (a title at the edge moves inward, an overlapping pair apart), repeated
    until all hold; none may move more than MAX_TITLE_SHIFT. Unchanged (the same floats) if all fit."""
    w = [text_mm(n, S["title"]) for n in names]
    lo = [PAGE_MARGIN + x / 2 for x in w]
    hi = [W - PAGE_MARGIN - x / 2 for x in w]
    gaps = lambda c: [(c[i + 1] - w[i + 1] / 2) - (c[i] + w[i] / 2) for i in range(len(c) - 1)]   # noqa: E731
    ok = lambda c: (all(g >= LABEL_GAP - 1e-9 for g in gaps(c))                                  # noqa: E731
                    and all(lo[i] - 1e-9 <= c[i] <= hi[i] + 1e-9 for i in range(len(c))))
    if ok(centres):
        return list(centres)
    c = np.array(centres, float)
    for _ in range(2000):
        c = np.clip(c, lo, hi)
        g = gaps(c)
        bad = [i for i, x in enumerate(g) if x < LABEL_GAP - 1e-9]
        if not bad:
            break
        for i in bad:
            need = LABEL_GAP - g[i] + 1e-6
            left_room, right_room = c[i] - lo[i], hi[i + 1] - c[i + 1]
            dl = min(need / 2, left_room) if right_room >= need / 2 else min(need - right_room, left_room)
            c[i] -= dl
            c[i + 1] += min(need - dl, right_room)
    shift = np.abs(c - np.array(centres))
    if not ok(list(c)) or shift.max() > MAX_TITLE_SHIFT:
        raise SystemExit(f"titles {names} do not fit their row within {MAX_TITLE_SHIFT} mm of their panels "
                         f"(largest shift {shift.max():.2f} mm)")
    return list(c)


_BBN_SCALE = {}


def bbn_inset_scale():
    """mm per A of the BB_N inset as drawn in fig04_bat_clean_nojsd_bbn (40 bins): no other bead's
    inset is drawn at a larger scale."""
    if "s" not in _BBN_SCALE:
        fig, info, _d = draw(40, True, False, True, "BB_n")
        plt.close(fig)
        _BBN_SCALE["s"] = info["inset"]["mm_per_A"]
    return _BBN_SCALE["s"]


def draw(nbins=40, floor=True, jsd=True, inset=False, bead="BB_n"):
    if bead != "BB_n" and jsd:
        raise SystemExit(f"{bead}: only --no-jsd (the ideal-decoder null of panel b exists for BB_N only)")
    dofs, n_frames, tag = compute(nbins, bead, need_null=jsd)
    ncols = BEADS[bead]["ncols"]                 # BB_N: NCOLS (6)
    rows = rows_of(dofs, ncols)
    if BEADS[bead]["split"]:                     # BB_C: the primary torsions and the offsets in two rows
        rows = [r for cls, items in rows for r in (
            [(cls, [d for d in items if d["kind"] == k]) for k in ("primary", "offset")
             if any(d["kind"] == k for d in items)] if cls == "torsion" else [(cls, items)])]
    H = 16.0 if jsd else 18.0                    # panel height
    # horizontal layout (mm)
    X0, GAP = 0.4, 3.2
    cls_w = 1.0 * S["cls"] * PT                  # rotated row label
    if jsd:
        GL = X0 + cls_w + 1.6                    # grid left
        blab_w = max(text_mm(d["name"], S["blab"]) for d in dofs)
        B_X1 = W - 0.6                           # panel b right frame
        B_X0 = B_X1 - B_W
        GR = B_X0 - blab_w - 1.5 - 6.0           # grid right, 6 mm clear of panel b's labels
    else:                                        # (a) alone: row label, y-axis label, y tick labels, grid
        for d in dofs:                           # densities per unit of the drawn x axis (A or deg)
            per = 1.0 / DEG if d["kind"] in ANGULAR else 1.0
            d["y_md"], d["y_fl"] = d["h_md"] * per, d["h_fl"] * per
            d["yticks"], d["ylabels"] = y_ticks(max(d["y_md"].max(), d["y_fl"].max()) * 1.10, H)
        tick_out = (LW["ticklen"] + LW["tickpad"]) * PT
        ytl_w = max(text_mm(s, S["tick"]) for d in dofs for s in d["ylabels"] if s)
        ytl_w1 = max(text_mm(s, S["tick"]) for _c, items in rows for s in items[0]["ylabels"] if s)   # first column
        ylab_w = 1.0 * S["ylab"] * PT
        YL = X0 + cls_w + 3.0 + ylab_w / 2       # centre of the rotated y-axis labels (one x for all rows)
        GL = YL + ylab_w / 2 + YTL_CLEAR + ytl_w1 + tick_out
        GAP = ytl_w + tick_out + YTL_CLEAR       # the next panel's y tick labels fit in every gap
        GR = W - 0.6 - REACH                     # an edge tick label may reach REACH past a frame
    pw = (GR - GL - GAP * (ncols - 1)) / ncols
    # vertical layout
    tk = (LW["ticklen"] + LW["tickpad"]) * PT
    title_h = 0.72 * S["title"] * PT
    LEG = 0.6 + 1.25 * S["legend"] * PT          # legend line
    TITLE_GAP = 1.3                              # title baseline above the panel top
    ticks_h = tk + 1.2 * S["tick"] * PT          # tick labels below a panel
    sub_h = 1.0 + 0.85 * S["sub"] * PT           # sub-label baseline below the tick labels
    ROW_GAP = 2.6
    y = LEG + 2.4 + title_h + TITLE_GAP          # first panel top
    tops = []
    for r in range(len(rows)):
        tops.append(y)
        y += H + ticks_h + sub_h + 0.3 * S["sub"] * PT + ROW_GAP + title_h + TITLE_GAP
    height = tops[-1] + H + ticks_h + sub_h + 0.35 * S["sub"] * PT + 0.6
    L = MM(height)
    md_fill = on_white(C_MD, MD_ALPHA)
    runs, blocks = {}, {}
    for r, (cls, items) in enumerate(rows):
        yt = tops[r]
        # a 5-panel row of long names is spread over the grid's full width (titles up to 22.6 mm
        # at 9 pt; the 6-column pitch is about 20 mm); other rows sit on the 6-column grid. With
        # --no-jsd the pitch is about 28 mm, the names fit, and the torsion row stays on the grid
        # (the other beads stay on their grid: title_centres moves long titles, BB_C's torsions split)
        spread = bead == "BB_n" and cls == "torsion" and len(items) > 1 and (
            jsd or max(text_mm(d["name"], S["title"]) for d in items) + LABEL_GAP > pw + GAP)
        pitch = (GR - GL - pw) / (len(items) - 1) if spread else pw + GAP
        tcx = title_centres([d["name"] for d in items], [GL + c * pitch + pw / 2 for c in range(len(items))])
        for c, d in enumerate(items):
            x = GL + c * pitch
            d["x"] = x
            ax = L.axes(x, yt, pw, H)
            d["ax"] = ax
            bins = d["bins"]
            hm, hf = (d["h_md"], d["h_fl"]) if jsd else (d["y_md"], d["y_fl"])
            ax.stairs(hm, bins, fill=True, color=md_fill, edgecolor=md_fill, lw=0, zorder=2)
            ax.stairs(hf, bins, color=C_FLOW, lw=LW["flow"], baseline=None, zorder=3)
            ax.set_xlim(bins[0], bins[-1])
            ax.set_ylim(0, max(hm.max(), hf.max()) * 1.10)
            if jsd:
                ax.yaxis.set_major_locator(NullLocator())
            else:                                # numbered y ticks, as the x ticks
                ax.yaxis.set_major_locator(FixedLocator(d["yticks"]))
                ax.set_yticklabels(d["ylabels"])
                ax.yaxis.set_minor_locator(NullLocator())
                ax.tick_params(axis="y", length=LW["ticklen"], width=LW["tick"], pad=LW["tickpad"],
                               direction="out", labelsize=S["tick"], colors=INK)
            set_ticks(ax, d, bins[0], bins[-1], pw)
            ax.tick_params(axis="x", length=LW["ticklen"], width=LW["tick"], pad=LW["tickpad"],
                           direction="out", labelsize=S["tick"], colors=INK)
            frame(ax)
            d["title_dx"] = tcx[c] - (x + pw / 2)
            L.text(tcx[c], yt - TITLE_GAP, d["name"], fontsize=S["title"], ha="center",
                   va="baseline", color=INK)
            run = runs.setdefault((cls, d["kind"]), dict(c0=c, c1=c, r=r))
            run.update(c0=min(run["c0"], c), c1=max(run["c1"], c), r=max(run["r"], r))
        blocks.setdefault(cls, []).append(yt + H / 2)
    for (cls, kind), run in runs.items():
        xs_ = [d["x"] for d in dofs if d["cls"] == cls and d["kind"] == kind]
        x0, x1 = min(xs_), max(xs_) + pw
        yb = tops[run["r"]] + H + ticks_h + sub_h
        xc, half = (x0 + x1) / 2, 0.5 * text_mm(SUBLABEL[kind], S["sub"])
        if xc + half > W - PAGE_MARGIN:          # (--bead) a long label under the last column ends on the page
            xc = W - PAGE_MARGIN - half
        run["dx"] = xc - (x0 + x1) / 2
        L.text(xc, yb, SUBLABEL[kind], fontsize=S["sub"], ha="center", va="baseline",
               color=INK)
    for cls, cs in blocks.items():               # --no-jsd: bold, so that the row label and the
        L.text(X0 + cls_w / 2, float(np.mean(cs)), CLASS_TITLE[cls], fontsize=S["cls"], rotation=90,
               ha="center", va="center", color=INK,  # y-axis label beside it do not read as one
               fontweight="normal" if jsd else "bold")
    if not jsd:                                  # y-axis label of the first panel of each row
        for yt in tops:
            L.text(YL, yt + H / 2, YLAB, fontsize=S["ylab"], rotation=90, ha="center",
                   va="center", color=INK)
    inset_info = None
    if inset:                                    # the bead's render in the empty part of a row
        where = BEADS[bead]["inset"]             # "bond" (BB_N: as requested), BB_C "torsion"
        r_b = [r for r, (cls, _it) in enumerate(rows) if cls == where][0]
        last = rows[r_b][1][-1]                  # the row's last panel (BB_N: N-CA)
        x_left = last["x"] + pw + REACH + 2.0    # clear of its frame and its edge tick labels
        x_right = W - 0.6
        nb = len(rows[r_b][1])                   # the empty columns: nb .. ncols - 1 (BB_N: 4-6)
        col4, col6 = GL + nb * (pw + GAP), GL + (ncols - 1) * (pw + GAP) + pw
        if r_b > 0:                              # under the row above's sub-label
            y_top = tops[r_b - 1] + H + ticks_h + sub_h + 0.25 * S["sub"] * PT + 1.2
        else:                                    # the first row (no External row): under the legend line
            y_top = (LEG - 0.25 * S["legend"] * PT) + 0.9 + 0.25 * S["legend"] * PT + 1.2
        if r_b + 1 < len(rows) and rows[r_b + 1][0] != where:
            y_bot = tops[r_b + 1] - TITLE_GAP - title_h - 1.5    # above the next row's titles
        else:                                    # BB_C: down past the offsets' row (its panels end further
            y_bot = height - 0.6                 # left) to the page's bottom margin
        cap = None if bead == "BB_n" else bbn_inset_scale()
        inset_info = bead_inset(L, (x_left, y_top, x_right, y_bot), (col4 + col6) / 2, bead, cap)
        inset_info["max_mm_per_A"] = cap
        L.fig.canvas.draw()                      # the inset must clear every other text and panel
        rend = L.fig.canvas.get_renderer()
        ib = inset_info["ax"].get_window_extent(rend)
        own = set(inset_info["ax"].texts)
        mmpx = 25.4 / L.fig.dpi
        for t in L.fig.findobj(Text):
            if t in own or not t.get_visible() or not t.get_text().strip():
                continue
            tb = t.get_window_extent(rend)
            gx = max(tb.x0 - ib.x1, ib.x0 - tb.x1)
            gy = max(tb.y0 - ib.y1, ib.y0 - tb.y1)
            if max(gx, gy) * mmpx < 0.8 and t.get_text() not in tuple(inset_info["parts"]):
                raise SystemExit(f"the {bead} inset comes within 0.8 mm of the text {t.get_text()!r}")
        for a in L.fig.axes:
            if a is inset_info["ax"]:
                continue
            ab = a.get_window_extent(rend)
            gx = max(ab.x0 - ib.x1, ib.x0 - ab.x1)
            gy = max(ab.y0 - ib.y1, ib.y0 - ab.y1)
            if max(gx, gy) * mmpx < 2.0:
                raise SystemExit(f"the {bead} inset comes within 2 mm of a panel")

    if jsd:
        # (b): one row per DOF, the class blocks centred on their rows of (a); the frame keeps the
        # same margin above the first row as below the last, which sits on (a)'s bottom row
        step = 1.22 * S["blab"] * PT                 # label pitch, mm
        hb, rd = 0.5 * BAR * step, 0.5 * DOT_MS * PT  # bar half-height, dot radius (mm)
        margin = 0.5 * LW["frame"] * PT + CLEAR + 0.15 + max(hb, rd)   # frame line to the outermost row
        b_bot = tops[-1] + H
        ys, names, vals, p95, sig, shift = [], [], [], [], [], {}
        for (cls, items), yt in zip(rows, tops):
            yc = yt + H / 2
            yb = [yc - (len(items) - 1) / 2 * step + k * step for k in range(len(items))]
            if yb[-1] > b_bot - margin:              # would crowd (b)'s bottom frame: move up
                shift[cls] = yb[-1] - (b_bot - margin)
                yb = [y - shift[cls] for y in yb]
            for d, y in zip(items, yb):
                ys.append(y)
                names.append(d["name"])
                vals.append(d["jsd"])
                p95.append(d["null_p95"])
                sig.append(d["sig"])
        vals, p95, ys, sig = np.array(vals), np.array(p95), np.array(ys), np.array(sig, bool)
        b_top = ys.min() - margin
        axb = L.axes(B_X0, b_top, B_W, b_bot - b_top)
        axb.set_ylim(b_bot, b_top)                   # mm from the top, downwards
        if floor:
            axb.barh(ys, p95, height=2 * hb, left=0, color=C_FLOOR, edgecolor=C_FLOOR, lw=0, zorder=1)
        axb.hlines(ys, 0, vals, color=C_STICK, lw=LW["stick"], zorder=2)
        if floor:                                    # filled: significant after Holm; open: not
            axb.plot(vals[sig], ys[sig], "o", ms=DOT_MS, mfc=C_FLOW, mec=C_FLOW, mew=0, ls="none",
                     zorder=3, clip_on=False, label="significant (Holm)")
            axb.plot(vals[~sig], ys[~sig], "o", ms=DOT_MS - OPEN_MEW, mfc="white", mec=C_FLOW,
                     mew=OPEN_MEW, ls="none", zorder=3, clip_on=False, label="not significant")
        else:
            axb.plot(vals, ys, "o", ms=DOT_MS, mfc=C_DOT, mec=C_DOT, mew=0, ls="none", zorder=3,
                     clip_on=False)
        med = float(np.median(vals))
        if not floor:
            axb.axvline(med, color=C_STICK, lw=0.6, ls=(0, (2.5, 1.5)), zorder=1)
        xmax = 0.10 if vals.max() < 0.095 and p95.max() < 0.095 else np.ceil(vals.max() / 0.05) * 0.05
        gap_min = check_marks(ys - b_top, vals, p95, floor, hb, rd, 0.0, b_bot - b_top, xmax)
        axb.set_xlim(0, xmax)
        bt = np.round(np.arange(0, xmax + 1e-9, 0.05), 6)
        axb.xaxis.set_major_locator(FixedLocator(bt))
        axb.set_xticklabels(["0" if v == 0 else f"{v:.2f}" for v in bt])
        for v, lab in zip(bt, axb.get_xticklabels()):  # the label on the right frame is pulled inside
            if np.isclose(v, xmax):
                lab.set_ha("right")
        axb.xaxis.set_minor_locator(NullLocator())
        axb.yaxis.set_major_locator(FixedLocator(ys))
        axb.set_yticklabels(names, fontsize=S["blab"], color=INK)
        axb.tick_params(axis="y", length=0, pad=1.5)
        axb.tick_params(axis="x", length=LW["ticklen"], width=LW["tick"], pad=LW["tickpad"],
                        direction="out", labelsize=S["tick"], colors=INK)
        frame(axb)
        axb.set_xlabel("Jensen–Shannon distance", fontsize=S["bx"], labelpad=1.5, color=INK, loc="right")
        if not floor:                                # as published: the median named above the frame
            L.text(B_X0 + med / xmax * B_W, b_top - 1.0, f"median {med:.3f}", fontsize=S["med"],
                   ha="center", va="baseline", color=INK)
    else:                                       # no panel (b): its numbers for the log only
        vals = np.array([d["jsd"] for d in dofs])
        p95 = np.array([d.get("null_p95", np.nan) for d in dofs])       # BB_N only
        sig = np.array([d.get("sig", False) for d in dofs], bool)
        shift, gap_min, med = {}, float("nan"), float(np.median(vals))

    # legend line: (a)'s two series and, over (b), the floor key; every swatch is centred on the
    # capitals of its label (baseline yb, cap middle yb - CAP/2 em)
    yl = LEG - 0.25 * S["legend"] * PT
    yb = yl + 0.9
    hx = GL + 0.5 * (GR - GL)

    def swatch(x, size, col, kind="patch", w=6.0, h=2.2):
        yc = yb - 0.5 * CAP * size * PT
        if kind == "patch":
            L.fig.add_artist(matplotlib.patches.Rectangle(
                (x / W, 1 - (yc + h / 2) / height), w / W, h / height, transform=L.fig.transFigure,
                facecolor=col, edgecolor=col, lw=0))
        else:
            L.fig.add_artist(matplotlib.lines.Line2D([x / W, (x + w) / W], [1 - yc / height] * 2,
                                                     transform=L.fig.transFigure, color=col,
                                                     lw=LW["flow"] * 1.5, solid_capstyle="butt"))

    items = [("patch", md_fill, "All-atom MD (reference)"), ("line", C_FLOW, "Flow decoder (generated)")]
    widths = [6.0 + 1.6 + text_mm(s, S["legend"]) for _k, _c, s in items]
    x = hx - (sum(widths) + 6.0) / 2
    for (kind, col, s), wdt in zip(items, widths):
        swatch(x, S["legend"], col, kind)
        L.text(x + 6.0 + 1.6, yb, s, fontsize=S["legend"], ha="left", va="baseline", color=INK)
        x += wdt + 6.0
    if floor and jsd:                            # key right-aligned on panel b's right frame
        kx = B_X1 - (6.0 + 1.6 + text_mm(KEY, S["key"]))
        swatch(kx, S["key"], C_FLOOR)
        L.text(kx + 6.0 + 1.6, yb, KEY, fontsize=S["key"], ha="left", va="baseline", color=INK)
    if jsd:                                      # panel letters on the legend line
        L.text(X0, yb, "(a)", fontsize=S["letter"], fontweight="bold", ha="left",
               va="baseline", color=INK)
        L.text(B_X0 - blab_w - 1.5, yb, "(b)", fontsize=S["letter"], fontweight="bold",
               ha="left", va="baseline", color=INK)
    smallest = check_type(L.fig)
    ntext = check_layout(L.fig)
    if inset_info is not None:                   # again with the legend drawn: the inset clears every text
        L.fig.canvas.draw()
        rend = L.fig.canvas.get_renderer()
        ib = inset_info["ax"].get_window_extent(rend)
        mmpx = 25.4 / L.fig.dpi
        own = set(inset_info["ax"].texts)
        for t in L.fig.findobj(Text):
            if t in own or not t.get_visible() or not t.get_text().strip() or t.get_text() in tuple(inset_info["parts"]):
                continue
            tb = t.get_window_extent(rend)
            if max(tb.x0 - ib.x1, ib.x0 - tb.x1, tb.y0 - ib.y1, ib.y0 - tb.y1) * mmpx < 0.8:
                raise SystemExit(f"the {bead} inset comes within 0.8 mm of the text {t.get_text()!r}")
    info = dict(height=height, pw=pw, H=H, n=n_frames, tag=tag, smallest=smallest, ntext=ntext,
                above=int((vals > p95).sum()), holm=int(sig.sum()), nd=len(vals), shift=shift,
                gap_min=gap_min, median=med, inset=inset_info, bead=bead, ncols=ncols,
                title_dx={d["name"]: d["title_dx"] for d in dofs if abs(d["title_dx"]) > 0},
                sub_dx={SUBLABEL[k]: run["dx"] for (_c, k), run in runs.items() if abs(run["dx"]) > 0})
    return L.fig, info, dofs


def stem_for(nbins=40, floor=True, jsd=True, inset=False, bead="BB_n"):
    if bead == "BB_n" and nbins == 40 and not jsd and inset:
        return "bat_distribution_bbn"

    if bead != "BB_n":                           # the other beads (--no-jsd only), in beads/
        return ("beads/fig04_bat_clean" + ("" if nbins == 40 else f"_bins{nbins}") + f"_nojsd_{bead}"
                + ("" if inset else "_noinset"))
    if not jsd:                                  # no panel (b): the floor does not apply
        return "fig04_bat_clean" + ("" if nbins == 40 else f"_bins{nbins}") + "_nojsd" + ("_bbn" if inset else "")
    return "fig04_bat_clean" + ("" if nbins == 40 else f"_bins{nbins}") + ("" if floor else "_nofloor")


def style():
    ns.apply()
    ns.use_arial()
    plt.rcParams.update({"savefig.bbox": "standard", "savefig.pad_inches": 0.0,
                         "path.simplify": False})     # every histogram vertex as computed


def build(nbins, floor, jsd=True, inset=False, bead="BB_n"):
    fig, i, dofs = draw(nbins, floor, jsd, inset, bead)
    stem = stem_for(nbins, floor, jsd, inset, bead)
    (HERE / stem).parent.mkdir(exist_ok=True)
    ns.save(fig, str(HERE / stem))
    plt.close(fig)
    if not jsd:
        rows_txt = f"{i['n']} frames" if i["n"] == 10000 else f"{i['n']} samples (both rings of 10000 frames)"
        print(f"{stem}: {W:.0f} x {i['height']:.1f} mm, panels {i['pw']:.1f} x {i['H']:.1f} mm; "
              f"{rows_txt}, {i['nd']} DOFs ({i['tag']}); {nbins} display bins; no JS panel; "
              f"y-axis label '{YLAB}' on each row; smallest type {i['smallest']:g} pt; "
              f"{i['ntext']} text boxes, none overlapping")
        print("  y ticks (density per A or per degree): " + "; ".join(
            f"{d['name']} {'/'.join(d['ylabels'])}" for d in dofs))
        if bead != "BB_n":
            print(f"  {bead}: {i['ncols']}-column grid; titles moved apart "
                  + (", ".join(f"{k} {v:+.2f} mm" for k, v in i["title_dx"].items()) or "nowhere")
                  + "; sub-labels moved onto the page "
                  + (", ".join(f"{k!r} {v:+.2f} mm" for k, v in i["sub_dx"].items()) or "nowhere"))
        if i["inset"]:
            q = i["inset"]
            name, sub = BEADS[bead]["head"]
            cap = q.get("max_mm_per_A")
            print(f"  {name}{'_' + sub if sub else ''} inset: {q['w']:.1f} x {q['h']:.1f} mm at ({q['left']:.1f}, "
                  f"{q['top']:.1f}) mm from the top left; molecule {q['mol_w']:.1f} mm wide ({q['px_mm'] * 25.4:.0f} dpi "
                  f"raster), {q['mm_per_A']:.2f} mm per A"
                  + ("" if cap is None else f" ({'capped at' if q['capped'] else 'below'} BB_N's {cap:.2f})")
                  + f"; atom labels {S_ATOM:g} pt, " + ", ".join(f"{n} {b['dist_mm']:.1f} mm" for n, b in q["labels"].items())
                  + f"; heading '{name}{'_' + sub if sub else ''} bead' right of it at x {q['head'][0]:.1f} mm, "
                  f"{q['head'][2]:.1f} mm wide")
        return
    if nbins == 40 and floor:
        np.savez_compressed(HERE / "fig04_bat_clean_data.npz",
                            names=np.array([d["name"] for d in dofs]),
                            labels=np.array([d["label"] for d in dofs]),
                            jsd=np.array([d["jsd"] for d in dofs]),
                            null_median=np.array([d["null_med"] for d in dofs]),
                            null_p95=np.array([d["null_p95"] for d in dofs]),
                            p_perm=np.array([d["p_perm"] for d in dofs]),
                            p_holm=np.array([d["p_holm"] for d in dofs]),
                            sig_holm=np.array([d["sig"] for d in dofs]),
                            nperm=20000)
    print(f"{stem}: {W:.0f} x {i['height']:.1f} mm, panels {i['pw']:.1f} x {i['H']:.1f} mm; "
          f"{i['n']} frames, {i['nd']} DOFs ({i['tag']}); {nbins} display bins; "
          f"{i['above']}/{i['nd']} JS distances above the ideal-decoder 95th percentile, {i['holm']} "
          f"significant after Holm; (b) blocks moved up {', '.join(f'{k} {v:.2f} mm' for k, v in i['shift'].items()) or 'none'}, "
          f"marks >= {i['gap_min']:.2f} mm inside the frame; smallest type {i['smallest']:g} pt; "
          f"{i['ntext']} text boxes, none overlapping")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--bins", type=int, default=40, help="display bins per panel")
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--no-jsd", action="store_true",
                    help="panel (a) alone, full width, with a y-axis label on each row")
    ap.add_argument("--bbn-inset", action="store_true",
                    help="with --no-jsd: the VMD render of the BB_N bead in the Bonds row's empty space")
    ap.add_argument("--bead", default="BB_n", choices=list(BEADS) + ["all"],
                    help="the decoder (default BB_n, Fig 4); 'all' = the five others; other beads need --no-jsd")
    ap.add_argument("--inset", action="store_true",
                    help="with --no-jsd: the bead's VMD render in the empty space of the Bonds row (BB_c: of its first "
                         "torsion row) (BB_n: = --bbn-inset)")
    a = ap.parse_args()
    if a.no_floor and a.no_jsd:
        ap.error("--no-floor and --no-jsd exclude each other (no panel b, no floor)")
    if (a.bbn_inset or a.inset) and not a.no_jsd:
        ap.error("--bbn-inset / --inset need --no-jsd (the inset sits where panel (b) would crowd it)")
    if a.bead != "BB_n" and (not a.no_jsd or a.bbn_inset):
        ap.error("--bead other than BB_n needs --no-jsd (and --inset, not --bbn-inset)")
    style()
    beads = [b for b in BEADS if b != "BB_n"] if a.bead == "all" else [a.bead]
    for b in beads:                              # no mix of old and new figures if a build fails
        if b != "BB_n":
            for ext in (".pdf", ".png"):
                (HERE / (stem_for(a.bins, not a.no_floor, not a.no_jsd, a.bbn_inset or a.inset, b) + ext)).unlink(
                    missing_ok=True)
    for b in beads:
        build(a.bins, not a.no_floor, not a.no_jsd, a.bbn_inset or a.inset, b)


if __name__ == "__main__":
    sys.exit(main())
