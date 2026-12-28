"""
Plot the energy distributions of the 120-molecule FF replica
before and after restrained molecular dynamics.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

from scipy.stats import gaussian_kde
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.font_manager import FontProperties  # noqa: E402
from matplotlib.ft2font import FT2Font  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.textpath import TextPath  # noqa: E402


from figures import plot_style as style

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA") or ROOT / "data").expanduser()
OUT = ROOT / "outputs" / "fig09"

CACHE = DATA / "caches" / "box_panels_cache_replica_1000.npz"

REFINED = (
    DATA / "decodes" / "box120_replica_k16" / "outputs" /
    "molsel_box_BAT_cg_box120rep1_1000frames_K16_weight_coords_refined2ps.npz"
)

NM = 120
DT_FS = 1.0

SHOWN = [500, 1000, 2000]

C_SEL = "#D55E00"

RAMP = [
    matplotlib.colors.to_hex(c)
    for c in plt.get_cmap("Purples")(
        np.linspace(0.52, 0.92, len(SHOWN))
    )
]
PAD = 20.0


def kde_whole(v, grid, lo, hi):
    """Density of the whole series on grid: KDE of the values within the axis widened by PAD,
    scaled by the fraction of the series inside that window."""
    win = (v >= lo - PAD) & (v <= hi + PAD)
    return gaussian_kde(v[win])(grid) * win.mean()


MM = 1 / 25.4

FS = dict(tick=9.0, axis=10.0, label=10.0, legend=10.0, letter=12.0)   # pt at the printed size (178 mm wide)
LW = dict(frame=1.0, tick=0.8, ticklen=3.5, curve=1.6, ref=1.4, ladder=1.2)
INK = "black"
GREY = "#3d3d3d"                              # (c) ladder line and open markers; legend sample of the decoded boxes
TAIL_EPS = 0.005                              # density rows: tails below 0.5% of the y range (< 0.09 mm) not drawn
MIN_PEAK_MM = 0.5                             # ... nor isolated stretches that never rise 0.5 mm above the frame
REF_DASH = (0, (4.0, 2.2))                    # reference MD: black dashed
plt.rcParams.update({
    "font.size": FS["tick"],
    "axes.linewidth": LW["frame"], "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.top": False, "ytick.right": False,
    "xtick.major.size": LW["ticklen"], "ytick.major.size": LW["ticklen"],
    "xtick.major.width": LW["tick"], "ytick.major.width": LW["tick"],
    "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "xtick.color": INK, "ytick.color": INK,
    "xtick.major.pad": 3.0, "ytick.major.pad": 3.0,
    "legend.frameon": False, "savefig.dpi": 600, "pdf.fonttype": 42, "path.simplify": False,
})
style.use_arial()

W = 178.0
BOT, ROW, GAP, NROW = 17.0, 17.0, 1.6, 4
PLOT_H = NROW * ROW + (NROW - 1) * GAP
TOP = 13.0
H = BOT + PLOT_H + TOP
XA, WA = 16.5, 51.0            # (a)
XB, WB = 86.0, 38.0            # (b)
XC, WC = 140.5, 35.5           # (c)
YLAB_A, YLAB_B = XA - 9.6, XB - 11.4          # centres of the shared, rotated y labels of (a) and (b)
PT = 25.4 / 72                                # mm per point


def axes_mm(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def advance_mm(s, size, style="normal"):
    """Pen advance of s in mm (glyph advances plus kerning): where text that follows it starts."""
    fp = FontProperties(family=plt.rcParams["font.family"], style=style, size=size)
    font = FT2Font(font_manager.findfont(fp))
    font.set_size(size, 72)
    adv, prev = 0.0, None
    for ch in s:
        gi = font.get_char_index(ord(ch))
        if prev is not None:
            adv += font.get_kerning(prev, gi, 0) / 64.0
        adv += font.load_char(ord(ch)).linearHoriAdvance / 65536.0
        prev = gi
    return adv * PT


def ink_right_mm(s, size, style="normal"):
    """Right end of the ink of s, measured from its pen origin, in mm."""
    fp = FontProperties(family=plt.rcParams["font.family"], style=style, size=size)
    return TextPath((0, 0), s, prop=fp).get_extents().x1 * PT


def stage_label(ax, w_mm, h_mm, lines, colour, size, right_pad=1.8, top_pad=1.6):
    """Label at the top right inside a panel, ink right-aligned. lines: list of strings; a line starting with
    'K ' is drawn as an italic K followed by the rest at K's pen advance (plain text: mathtext would sit 0.3 mm
    high in the PDF only)."""
    fp = FontProperties(family=plt.rcParams["font.family"], size=size)
    cap = TextPath((0, 0), "H", prop=fp).get_extents().y1 * PT     # cap height of the font in use
    base = h_mm - top_pad - cap
    for line in lines:
        if line.startswith("K "):
            rest = line[1:]
            kadv = advance_mm("K", size, "italic")
            x0 = w_mm - right_pad - (kadv + ink_right_mm(rest, size))
            ax.text(x0 / w_mm, base / h_mm, "K", transform=ax.transAxes, ha="left", va="baseline",
                    fontsize=size, fontstyle="italic", color=colour)
            ax.text((x0 + kadv) / w_mm, base / h_mm, rest, transform=ax.transAxes, ha="left", va="baseline",
                    fontsize=size, color=colour)
        else:
            x0 = w_mm - right_pad - ink_right_mm(line, size)
            ax.text(x0 / w_mm, base / h_mm, line, transform=ax.transAxes, ha="left", va="baseline",
                    fontsize=size, color=colour)
        base -= 1.15 * size * PT


def series():
    """Use the same surviving boxes at every checkpoint and for the reference."""

    with np.load(REFINED) as r, np.load(CACHE) as d:

        ck = r["checkpoints"].tolist()
        U = r["U_t"] / NM

        if ck != [0, 200, 400, 500, 1000, 1500, 2000] or U.shape != (7, 1000):
            raise ValueError("Unexpected replica checkpoints or frame count")

        if float(r["dt_fs"]) != DT_FS or not np.array_equal(
            r["orig_index"], np.arange(1000)
        ):
            raise ValueError("Unexpected time step or frame order")

        surv = np.isfinite(U).all(axis=0)

        at = {
            s: U[i, surv]
            for i, s in enumerate(ck)
        }

        ref = d["ref_Ub"][surv] / NM

        ui = {
            k: d[f"{k}_Uint"][surv] / NM
            for k in ("ref", "k16", "k16md")
        }

    if not np.isfinite(ref).all():
        raise ValueError("Nonfinite reference energies in surviving frames")

    ui = {
        k: v[np.isfinite(v)]
        for k, v in ui.items()
    }

    print(f"Surviving configurations: {surv.sum()} / {surv.size}")
    print(f"Reference median: {np.median(ref):.6f} kJ/mol per molecule")

    return at, ref, ui, ck, surv


def ps(s):
    return f"{s * DT_FS / 1000:g}"


def drawn(h, ymax, row_mm, grid):
    """h for drawing only: points below TAIL_EPS * ymax become NaN, except the one next to each drawn stretch, so the
    flat zero tails do not lie on the bottom frame and every curve still ends on it. A stretch that never rises
    MIN_PEAK_MM above the frame (a few boxes far in a tail) would only tint the frame, as in version 1, and is not
    drawn either; it is returned for the log. Stored curves stay complete."""
    k0 = h >= TAIL_EPS * ymax
    keep = k0.copy()
    keep[:-1] |= k0[1:]
    keep[1:] |= k0[:-1]
    edges = np.flatnonzero(np.diff(np.r_[0, keep.astype(int), 0]))
    skipped = []
    for s, e in zip(edges[::2], edges[1::2]):
        peak = h[s:e].max() / ymax * row_mm
        if peak < MIN_PEAK_MM:
            keep[s:e] = False
            skipped.append(f"{grid[s]:.1f} to {grid[e - 1]:.1f} kJ/mol (peak {peak:.2f} mm)")
    return np.where(keep, h, np.nan), skipped


def stack(fig, x, w, rows, ref, lo, hi, xlabel, xticks, yticks, ymax, key, store, hide_bottom_zero=False):
    """rows: list of (label, values, colour). One boxed axes per row, shared x, density on one scale."""
    n = len(rows)
    rh = (PLOT_H - (n - 1) * GAP) / n
    grid = np.linspace(lo, hi, 400)
    href = kde_whole(ref, grid, lo, hi)
    store[f"{key}_grid"], store[f"{key}_ref"] = grid, href
    axs = []
    for i, (lab, v, colour) in enumerate(rows):
        y = BOT + (n - 1 - i) * (rh + GAP)
        ax = axes_mm(fig, x, y, w, rh)
        h = kde_whole(v, grid, lo, hi)
        store[f"{key}_row{i}"] = h
        dref, sk_ref = drawn(href, ymax, rh, grid)
        dh, sk = drawn(h, ymax, rh, grid)
        ax.plot(grid, dref, color=INK, lw=LW["ref"], ls=REF_DASH, zorder=4)
        ax.plot(grid, dh, color=colour, lw=LW["curve"], zorder=3, solid_capstyle="butt")
        for sp in ax.spines.values():
            sp.set_zorder(5)                      # frames above the curves
        ax.set_xlim(lo, hi)
        ax.set_ylim(0, ymax)
        ax.set_xticks(xticks)
        ax.set_yticks(yticks)
        ylabels = [f"{t:g}" for t in yticks]
        if hide_bottom_zero and i == n - 1 and yticks[0] == 0:
            ylabels[0] = ""                       # it sat 0.9 mm above the x tick label at the corner
        ax.set_yticklabels(ylabels)
        if i < n - 1:
            ax.tick_params(axis="x", labelbottom=False)
        stage_label(ax, w, rh, lab.split("\n"), colour, FS["label"])
        out = 100 * np.mean((v < lo) | (v > hi))
        print(f"    {key} row {i} {lab.replace(chr(10), ' '):18s} n {v.size:4d}  median {np.median(v):9.2f}  "
              f"vs ref {np.median(v) - np.median(ref):+6.2f}  KDE max {h.max():.4f}  outside axis {out:.2f}%")
        for who, s in (("reference", sk_ref), ("stage", sk)):
            if s:
                print(f"      not drawn ({who}, never {MIN_PEAK_MM} mm above the frame): " + "; ".join(s))
        axs.append(ax)
    axs[-1].set_xlabel(xlabel, fontsize=FS["axis"], labelpad=3.0)
    axs[-1].xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda t, _p: f"{t:.0f}".replace("-", "−")))
    return axs, href


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    at, ref, ui, ck, surv = series()
    fig = plt.figure(figsize=(W * MM, H * MM))
    store = {}
    sel = "K = 16\nselected"                      # italic K drawn by stage_label()

    # shared density scale per panel: 12% headroom over the tallest curve of the panel
    lo_a, hi_a, lo_b, hi_b = -245.0, -190.0, -30.0, 10.0
    ga, gb = np.linspace(lo_a, hi_a, 400), np.linspace(lo_b, hi_b, 400)
    tops_a = [kde_whole(v, ga, lo_a, hi_a).max() for v in [ref] + [at[s] for s in [0] + SHOWN]]
    tops_b = [kde_whole(v, gb, lo_b, hi_b).max() for v in (ui["ref"], ui["k16"], ui["k16md"])]
    ymax_a, ymax_b = 1.12 * max(tops_a), 1.12 * max(tops_b)

    print("  a  total energy per molecule")
    axa, _ = stack(fig, XA, WA, [(sel, at[0], C_SEL)] + [(f"+ {ps(s)} ps", at[s], c) for s, c in zip(SHOWN, RAMP)],
                   ref, lo_a, hi_a, "Total energy per molecule\n(kJ mol$^{-1}$)", [-240, -225, -210, -195],
                   [0, 0.1], ymax_a, "a", store)
    print("  b  intermolecular energy per molecule")
    axb, _ = stack(fig, XB, WB, [(sel, ui["k16"], C_SEL), (f"+ {ps(SHOWN[-1])} ps", ui["k16md"], RAMP[-1])],
                   ui["ref"], lo_b, hi_b, "Intermolecular energy per\nmolecule (kJ mol$^{-1}$)", [-30, -20, -10, 0, 10],
                   [0, 0.05, 0.1, 0.15], ymax_b, "b", store, hide_bottom_zero=True)
    # one y label per stacked panel, centred on the stack
    for xc in (YLAB_A, YLAB_B):
        fig.text(xc / W, (BOT + PLOT_H / 2) / H, "Density (mol kJ$^{-1}$)", rotation=90, ha="center",
                 va="center", fontsize=FS["axis"])

    # (c) the whole ladder; the reference median is the dashed zero line
    axc = axes_mm(fig, XC, BOT, WC, PLOT_H)
    t = np.array(ck) * DT_FS / 1000.0
    med = np.array([np.median(at[s]) - np.median(ref) for s in ck])
    store["c_t"], store["c_median_excess"] = t, med
    axc.axhline(0, color=INK, lw=LW["ref"], ls=REF_DASH, zorder=1)
    axc.plot(t, med, "-", lw=LW["ladder"], color=GREY, zorder=2)
    axc.plot(t, med, "o", ms=5.5, mfc="white", mec=GREY, mew=1.0, zorder=3)
    for s, colour in zip([0] + SHOWN, [C_SEL] + RAMP):
        axc.plot([s * DT_FS / 1000.0], [np.median(at[s]) - np.median(ref)], "o", ms=7.5, mfc=colour,
                 mec=colour, zorder=4)
    axc.set_xlim(-0.2, 2.2)                       # v1: -0.12, 2.12 (the y tick at 15 touched the K = 16 marker)
    axc.set_xticks([0, 0.5, 1, 1.5, 2])
    axc.set_xticklabels(["0", "0.5", "1", "1.5", "2"])
    axc.set_ylim(-1, 16)
    axc.set_yticks([0, 5, 10, 15])
    axc.set_xlabel("Restrained MD (ps)", fontsize=FS["axis"], labelpad=3.0)
    axc.set_ylabel("Median excess (kJ mol$^{-1}$)", fontsize=FS["axis"], labelpad=3.0)

    # legend above the panels, as in the examples
    handles = [Line2D([], [], color=INK, lw=LW["ref"], ls=REF_DASH), Line2D([], [], color=GREY, lw=LW["curve"])]
    fig.legend(handles, ["Reference MD", "Decoded boxes"], loc="upper center", ncol=2, fontsize=FS["legend"],
               bbox_to_anchor=(0.5, 1 - 0.6 / H), handlelength=2.6, columnspacing=3.0, handletextpad=0.7,
               borderaxespad=0.0)
    ytop = BOT + PLOT_H
    for x0, letter in ((1.0, "(a)"), (YLAB_B - 2.4, "(b)"), (XC - 12.6, "(c)")):
        fig.text(x0 / W, (ytop + 2.2) / H, letter, fontsize=FS["letter"], fontweight="bold", ha="left",
                 va="bottom")

    fig.canvas.draw()
    tb = fig.get_tightbbox(fig.canvas.get_renderer())
    wi, hi_ = fig.get_size_inches()
    if tb.x0 < -1e-6 or tb.y0 < -1e-6 or tb.x1 > wi + 1e-6 or tb.y1 > hi_ + 1e-6:
        sys.exit(f"content outside the page: {tb} vs {wi:.3f} x {hi_:.3f} in")
    stem = str(OUT / "box_energy")
    fig.savefig(stem + ".pdf")
    fig.savefig(stem + ".png", dpi=600)
    plt.close(fig)
    np.savez(OUT / "box_energy_data.npz", surv=surv, ymax_a=ymax_a, ymax_b=ymax_b, tail_eps=TAIL_EPS,
             min_peak_mm=MIN_PEAK_MM, **store)
    print("  c  ladder (ps: median excess) " + ", ".join(f"{x:g}: {y:+.2f}" for x, y in zip(t, med)))
    print(f"  density scales: (a) 0-{ymax_a:.4f}, (b) 0-{ymax_b:.4f} mol/kJ")
    print(f"wrote {stem}.pdf/.png ({W:.0f} x {H:.1f} mm), survivors {surv.sum()} of {surv.size}")


if __name__ == "__main__":
    main()
