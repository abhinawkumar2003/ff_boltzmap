"""
Plot the total potential-energy distribution of each selection stage
after pooled Boltzmann reweighting (Figure S16).

Four stacked panels, one per stage: no selection (pure flow), bead-level
COM penalty (M = 200), and molecule-level selection with K = 16 and
K = 64. Each panel shows

    the reference MD                                  (blue line)
    the stage's structures reweighted to exp(-beta U)  (filled)
    the same structures unweighted                    (dashed)

and the Kish ESS of the reweighting weights.

Weights: the plain-Boltzmann log weights of Table 1's paper runs
(figures/ess/compute_ess.py: pure flow -beta U - ln q; K = 1
-beta U - S + kappa sum E; K > 1 LSE_j A_j - ln K + kappa sum E), on
all 10,000 frames with a finite weight and energy (9,997 for the pure
flow, 10,000 otherwise). They are pooled over the frames and capped at
the 99th percentile, 100 (1 - 1 / sqrt(10,000)), of the finite log
weights. The cap and the frame set differ slightly from Table 1's
(98.99985th percentile, 9,997 frames), so the ESS here can differ from
Table 1's in the last digit.

Curves: Gaussian kernel density estimates (scipy gaussian_kde, Scott's
rule, weighted), fitted to the energies within the axis range widened by
40 kJ/mol on each side and scaled by the share of the weight inside it,
so each curve's area is the share of its ensemble near the axis. The
reference is the 10,000 stride-5 frames of the reference MD, as in
Figure 7. The style and layout are Figure 7's (figures/fig07).

Outputs (outputs/figS16/):
    pooled_reweighting.pdf, pooled_reweighting.png
    pooled_reweighting_data.npz   curves, ESS, number of structures
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle
from matplotlib.ticker import FixedLocator, NullLocator
from scipy.stats import gaussian_kde

from figures.ess import compute_ess as ess
from figures.fig07 import plot_energy_tiers as f7
from figures.fig07.compute_energy_tiers import load_energy


ROOT = Path(__file__).resolve().parents[2]

OUT = ROOT / "outputs" / "figS16"

N_TOTAL = 10000

CAP_PCT = 100.0 * (1.0 - 1.0 / np.sqrt(N_TOTAL))     # 99.0

GRID = np.linspace(f7.LO, f7.HI, 320)                  # KDE grid (kJ/mol)

PAD = 40.0                                             # KDE fit beyond each axis end

DASH = (0, (2.4, 1.3))                                 # unweighted curves

KEY_GREY = "#6E6E6E"

KEY_ROWS = 3

ESS_FMT = "ESS = {:,.0f}"

PT, S, LW, CAP, INK = f7.PT, f7.S, f7.LW, f7.CAP, f7.INK


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------

def pooled_weights():
    """Energies and P99-capped pooled weights of the four stages."""

    groups, masses = ess.bead_groups()

    R = np.load(ess.DATA / "caches" / "cg50k.npy")[ess.SRC].astype(float)

    runs = [
        ess.paper_pure_flow(R, groups, masses),
        ess.paper_bead_k1(R, groups, masses),
        ess.paper_molsel(16, R, groups, masses),
        ess.paper_molsel(64, R, groups, masses),
    ]

    stages = []

    for (name, _colour), (lw, U) in zip(f7.TIERS, runs):

        finite = np.isfinite(lw) & np.isfinite(U)

        lw = lw[finite]

        capped = np.minimum(lw, np.percentile(lw, CAP_PCT))

        w = np.exp(capped - capped.max())

        stages.append({
            "name": name,
            "U": U[finite],
            "w": w,
            "n": int(finite.sum()),
            "ess": float(w.sum() ** 2 / (w ** 2).sum()),
        })

    return stages


def kde_whole(v, w=None):
    """Density of the whole ensemble on GRID (mol/kJ)."""

    keep = np.isfinite(v) if w is None else np.isfinite(v) & np.isfinite(w) & (w > 0)

    v = v[keep]
    w = None if w is None else w[keep]

    win = (v >= f7.LO - PAD) & (v <= f7.HI + PAD)

    frac = win.mean() if w is None else w[win].sum() / w.sum()

    k = gaussian_kde(v[win], weights=None if w is None else w[win])

    return k(GRID) * frac


# ---------------------------------------------------------------------------
# figure
# ---------------------------------------------------------------------------

class Page:
    """A page 85 mm wide laid out in mm from its top-left corner."""

    def __init__(self, h):
        self.w, self.h = f7.W, h
        self.fig = plt.figure(figsize=(self.w / 25.4, h / 25.4))

    def axes(self, x, y_top, w, h):
        return self.fig.add_axes([x / self.w, (self.h - y_top - h) / self.h,
                                  w / self.w, h / self.h])

    def text(self, x, y, s, **kw):              # y = baseline (or centre)
        return self.fig.text(x / self.w, 1 - y / self.h, s, **kw)

    def line(self, x0, x1, y, **kw):
        ln = Line2D([x0 / self.w, x1 / self.w], [1 - y / self.h] * 2,
                    transform=self.fig.transFigure, **kw)
        self.fig.add_artist(ln)

    def rect(self, x0, x1, y_top, y_bot, **kw):
        r = Rectangle((x0 / self.w, 1 - y_bot / self.h), (x1 - x0) / self.w,
                      (y_bot - y_top) / self.h, transform=self.fig.transFigure, **kw)
        self.fig.add_artist(r)


def geometry():
    """Horizontal frame edges and vertical layout (mm), as Figure 7's."""

    ylab_w = 1.0 * S["axis"] * PT
    tick_out = (LW["ticklen"] + LW["tickpad"]) * PT

    ytl_w = max(f7.text_mm(f7.fmt(v, 2) if v else "0", S["tick"]) for v in f7.YTICKS)

    axl = 0.4 + ylab_w + 1.4 + ytl_w + tick_out
    axr = f7.W - 0.4 - 0.5 * f7.text_mm(f7.fmt(f7.XTICKS[-1]), S["tick"])

    key_h = 0.5 + KEY_ROWS * 1.2 * S["key"] * PT
    top0 = key_h + 1.6
    tops = [top0 + i * (f7.PH + f7.PGAP) for i in range(4)]
    bot = tops[-1] + f7.PH

    xlab_base = bot + tick_out + 1.0 * S["tick"] * PT + 1.3 + CAP * S["axis"] * PT

    return dict(axl=axl, axr=axr, top0=top0, tops=tops, bot=bot,
                xlab_base=xlab_base,
                height=xlab_base + 0.25 * S["axis"] * PT + 0.9)


def draw_key(page, x_right, size):
    """Three-row key above the top panel."""

    entries = [("ref", "Reference MD"), ("fill", "Pooled reweighting, P99 cap"),
               ("dash", "Unweighted")]

    pitch = 1.2 * size * PT

    xt = x_right - max(f7.advance_mm(t, size) for _k, t in entries)

    for k, (kind, text) in enumerate(entries):

        yb = 0.5 + (k + 1) * pitch - 0.25 * size * PT

        page.text(xt, yb, text, fontsize=size, ha="left", va="baseline", color=INK)

        yc = yb - 0.5 * CAP * size * PT

        xs0, xs1 = xt - 1.6 - 6.0, xt - 1.6

        if kind == "ref":
            page.line(xs0, xs1, yc, color=f7.C_REF, lw=LW["ref"] * 1.5,
                      solid_capstyle="butt")
        elif kind == "dash":
            page.line(xs0, xs1, yc, color=KEY_GREY, lw=LW["tier"] * 1.5, ls=DASH,
                      dash_capstyle="butt")
        else:
            page.rect(xs0, xs1, yb - CAP * size * PT, yb,
                      facecolor=f7.on_white(KEY_GREY, f7.FILL_ALPHA),
                      edgecolor=KEY_GREY, lw=LW["tier"], joinstyle="miter")


def draw(curves, stages):
    """The four panels, the axis labels and the key."""

    G = geometry()

    page = Page(G["height"])

    AXL, AXR = G["axl"], G["axr"]
    AW = AXR - AXL

    for i, ((name, colour), lines, stage) in enumerate(zip(f7.TIERS, f7.LABELS, stages)):

        top = G["tops"][i]

        ax = page.axes(AXL, top, AW, f7.PH)

        reweighted, unweighted = curves["pooled"][i], curves["unweighted"][i]

        ax.fill_between(GRID, 0, reweighted,
                        color=f7.on_white(colour, f7.FILL_ALPHA), lw=0, zorder=2)
        ax.plot(GRID, reweighted, color=colour, lw=LW["tier"], zorder=3,
                solid_joinstyle="round")
        ax.plot(GRID, unweighted, color=colour, lw=LW["tier"], ls=DASH,
                zorder=3.5, dash_joinstyle="round", dash_capstyle="butt")
        ax.plot(GRID, curves["reference"], color=f7.C_REF, lw=LW["ref"],
                zorder=4, solid_joinstyle="round")

        ax.set_xlim(f7.LO, f7.HI)
        ax.set_ylim(0, f7.YMAX)

        ax.xaxis.set_major_locator(FixedLocator(f7.XTICKS))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_major_locator(FixedLocator(f7.YTICKS))
        ax.yaxis.set_minor_locator(NullLocator())

        ax.set_yticklabels([f7.fmt(v, 2) if v else "0" for v in f7.YTICKS])
        ax.set_xticklabels([f7.fmt(v) for v in f7.XTICKS])

        ax.tick_params(length=LW["ticklen"], width=LW["tick"],
                       pad=LW["tickpad"], direction="out", labelsize=S["tick"],
                       colors=INK, labelbottom=(i == 3))

        f7.frame(ax)

        # the stage label and, under it, the ESS of the drawn weights
        label = lines + [[(ESS_FMT.format(stage["ess"]), False)]]

        box, _ = f7.place_label(page, ax, AXR - f7.LAB_PAD_X,
                                top + f7.LAB_PAD_Y, label, S["label"])

        # the label must stay at least 1 mm above every curve it spans
        x0 = f7.LO + (box[0] - AXL) / AW * (f7.HI - f7.LO)
        x1 = f7.LO + (box[1] - AXL) / AW * (f7.HI - f7.LO)
        y_label = (top + f7.PH - box[3]) / f7.PH * f7.YMAX

        for h, lw in ((reweighted, LW["tier"]), (unweighted, LW["tier"]),
                      (curves["reference"], LW["ref"])):
            inside = (GRID >= x0) & (GRID <= x1)
            peak = max(h[inside].max(initial=-np.inf), np.interp([x0, x1], GRID, h).max())
            gap = (y_label - peak) / f7.YMAX * f7.PH - 0.5 * lw * PT
            if gap < f7.LAB_CLEAR:
                raise SystemExit(f"the label of {name!r} is {gap:.2f} mm from a curve")

    ylab_w = 1.0 * S["axis"] * PT

    page.text(0.4 + ylab_w / 2, (G["tops"][0] + G["bot"]) / 2,
              "Density (mol kJ$^{-1}$)", fontsize=S["axis"], rotation=90,
              ha="center", va="center", color=INK)

    page.text(AXL + AW / 2, G["xlab_base"], "Potential energy (kJ mol$^{-1}$)",
              fontsize=S["axis"], ha="center", va="baseline", color=INK)

    draw_key(page, AXR, S["key"])

    return page.fig, G["height"]


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    stages = pooled_weights()

    reference = load_energy("reference")

    curves = {
        "reference": kde_whole(reference),
        "pooled": [kde_whole(s["U"], s["w"]) for s in stages],
        "unweighted": [kde_whole(s["U"]) for s in stages],
    }

    peak = max([curves["reference"].max()]
               + [c.max() for c in curves["pooled"] + curves["unweighted"]])

    assert peak <= 0.94 * f7.YMAX, f"a curve reaches {peak:.4f} mol/kJ"

    for s in stages:
        print(f"{s['name']:14s} {s['n']:6,d} structures   ESS (P99 cap) {s['ess']:7.2f}")

    f7.style()

    fig, height = draw(curves, stages)

    stem = OUT / "pooled_reweighting"

    f7.ns.save(fig, str(stem))

    plt.close(fig)

    np.savez_compressed(
        f"{stem}_data.npz",
        grid=GRID,
        reference=curves["reference"],
        pooled=np.array(curves["pooled"]),
        unweighted=np.array(curves["unweighted"]),
        stages=np.array([s["name"] for s in stages]),
        ess=np.array([s["ess"] for s in stages]),
        n_structures=np.array([s["n"] for s in stages]),
        cap_percentile=CAP_PCT,
    )

    print(f"\nPage {f7.W:.0f} x {height:.1f} mm")
    print(f"Saved {stem}.pdf, {stem}.png and {stem}_data.npz")


if __name__ == "__main__":
    main()
