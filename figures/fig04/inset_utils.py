"""
Position atom labels on molecular insets for BAT distribution plots.
"""

import numpy as np

GAP_MM = 0.45

# Default atom names and connectivity for BB_N
BEAD = ("N", "H1", "H2", "H3", "CA", "HA", "C", "O")

BONDS = (
    ("N", "H1"),
    ("N", "H2"),
    ("N", "H3"),
    ("N", "CA"),
    ("CA", "HA"),
    ("CA", "C"),
    ("C", "O"),
)


def place_labels(ink, cen, px_mm, fontsize, names=BEAD, bonds=BONDS):
    """Greedy placement of the labels on white, just outside their atoms (the BB_N figure's rule).
    Candidates: the label's box moved out from the atom centre in 24 directions until it clears all
    ink by GAP_MM; score = distance from the atom (short wins) + a penalty for pointing along one of
    the atom's bonds + a penalty for crowding labels placed earlier. Crowded atoms go first."""
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties
    from matplotlib.textpath import TextPath
    from scipy import ndimage
    fp = FontProperties(family=plt.rcParams["font.family"], size=fontsize)
    gap = GAP_MM * px_mm
    near = ndimage.distance_transform_edt(~ink) <= gap                     # ink plus the gap, any direction
    H, W = ink.shape
    nbr = {n: [b if a == n else a for a, b in bonds if n in (a, b)] for n in names}
    boxes, out = [], {}
    for n in sorted(names, key=lambda n: -len(nbr[n])):                   # stable: ties keep the pdb order
        ext = TextPath((0, 0), n, prop=fp).get_extents()                  # ink box, pt, from the pen origin
        w, h = ext.width / 72 * 25.4 * px_mm, ext.height / 72 * 25.4 * px_mm
        best = None
        for k in range(24):
            ang = 2 * np.pi * k / 24
            u = np.array([np.cos(ang), -np.sin(ang)])                     # image rows grow downwards
            for d in np.arange(0.5, 40.0, 0.5) * px_mm:
                c = cen[n] + d * u
                x0, x1, y0, y1 = int(c[0] - w / 2), int(c[0] + w / 2) + 1, int(c[1] - h / 2), int(c[1] + h / 2) + 1
                if x0 < 0 or y0 < 0 or x1 >= W or y1 >= H:
                    break
                if near[y0:y1, x0:x1].any():
                    continue
                along = max((float(np.dot(u, (cen[m] - cen[n]) / np.linalg.norm(cen[m] - cen[n])))
                             for m in nbr[n]), default=-1.0)
                crowd = sum(max(0.0, 2.5 * px_mm - max(abs(c[0] - b[0]) - (w + b[2]) / 2,
                                                       abs(c[1] - b[1]) - (h + b[3]) / 2)) for b in boxes)
                score = d / px_mm + 4.0 * max(0.0, along - 0.3) + 3.0 * crowd / px_mm
                if best is None or score < best[0]:
                    best = (score, c, w, h, d)
                break                                                     # the first clear distance along u
        if best is None:
            raise SystemExit(f"no place for the label {n}")
        _s, c, w, h, d = best
        boxes.append((c[0], c[1], w, h))
        k = 25.4 / 72 * px_mm                                             # px per pt
        origin = (c[0] - 0.5 * (ext.x0 + ext.x1) * k, c[1] + 0.5 * (ext.y0 + ext.y1) * k)
        out[n] = dict(centre=c, w=w, h=h, dist_mm=d / px_mm, origin=origin)
    return out
