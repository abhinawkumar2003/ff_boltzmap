"""
Utilities for analyzing bond-angle-torsion (BAT) distributions
from reference configurations and normalizing-flow predictions.
"""

import pickle
import re

import numpy as np
from scipy.spatial.distance import jensenshannon

EXT_NAME = {
    "translation x": "x",
    "translation y": "y",
    "translation z": "z",
    "rotation phi": "φ",
    "rotation theta": "θ",
    "rotation omega": "ω",
}


def _is_hydrogen(atom):
    """Robust H test: element -> mass -> name-initial fallback."""
    try:
        if atom.element:
            return atom.element == "H"
    except Exception:
        pass
    try:
        if atom.mass and atom.mass < 1.5:
            return True
    except Exception:
        pass
    return atom.name[:1] == "H"


def bat_label_variants(bat_path):
    """Derive candidate label lists from a pickled MDAnalysis BAT object,
    matching the column layouts produced by the BoltzMap input pipeline.

    Returns a dict {n_columns: (labels, tag)} covering:
      * full 3N                 (raw results.bat)
      * internal 3N-6           (external dropped, root+all internal kept)
      * nterm-bb masked  9 + K  (external+root kept, H-bonds dropped)  <- BB_n
      * other-bead masked    K  (external+root dropped, H-bonds dropped)
    where K = (#non-root bonds - #H-bonds) + #angles + #torsions.
    """
    import pickle
    with open(bat_path, "rb") as f:
        bat = pickle.load(f)
    num = {a.index: i + 1 for i, a in enumerate(bat._ag.atoms)}
    root = list(bat._root.atoms)
    tors = list(bat._torsions)

    def nm(a):
        return num[a.index]

    full = [f"translation {c}" for c in "xyz"] + \
           [f"rotation {a}" for a in ("phi", "theta", "omega")]
    a0, a1, a2 = root
    full += [f"Bond {a0.name}-{a1.name}",
             f"Bond {a1.name}-{a2.name}",
             f"Angle {a0.name}-{a1.name}-{a2.name}"]
    for t in tors:
        b = list(t.atoms)
        full.append(f"Bond {b[0].name}-{b[1].name} ({nm(b[0])}-{nm(b[1])})")
    for t in tors:
        b = list(t.atoms)
        full.append(f"Angle {b[0].name}-{b[1].name}-{b[2].name} "
                    f"({nm(b[0])}-{nm(b[1])}-{nm(b[2])})")
    for t in tors:
        b = list(t.atoms)
        full.append(f"Torsion {'-'.join(x.name for x in b)} "
                    f"({'-'.join(str(nm(x)) for x in b)})")

    n_nr = len(tors)                       # non-root atoms = N-3
    block = full[9:]                       # bonds+angles+torsions, length 3*n_nr
    h_inds = [i for i in range(n_nr) if _is_hydrogen(bat._ag1.atoms[i])]
    keep = [i for i in range(3 * n_nr) if i not in h_inds]  # H removal hits bond block only
    block_kept = [block[i] for i in keep]

    internal = full[9:]
    nterm_bb = full[:9] + block_kept
    other = block_kept

    variants = {}
    for labels, tag in [
            (full, "raw 3N (results.bat)"),
            (internal, "internal 3N-6 (external dropped, root+all internal kept)"),
            (nterm_bb, "BB_n masked (external+root kept, H-bonds dropped)"),
            (other, "other-bead masked (external+root dropped, H-bonds dropped)"),
    ]:
        variants.setdefault(len(labels), (labels, tag))
    return variants


def load_arrays(npz_path):
    """Load the two (N, F) arrays plus optional labels from an .npz archive.

    Returns (samples, targets, labels).
    """
    data = np.load(npz_path, allow_pickle=True)
    keys = list(data.keys())

    # --- locate label array, if any ---
    labels = None
    for k in ("labels", "names", "feature_names", "titles", "columns", "feature_labels"):
        if k in data:
            labels = [str(x) for x in np.atleast_1d(data[k]).ravel().tolist()]
            break

    # --- locate the two main 2-D numeric arrays ---
    def looks_like(name, needles):
        n = name.lower()
        return any(t in n for t in needles)

    sample_key = target_key = None
    for k in keys:
        if looks_like(k, ("sample", "gen", "flow", "pred", "model")):
            sample_key = sample_key or k
        if looks_like(k, ("target", "ref", "true", "md", "data")):
            target_key = target_key or k

    # Fallback: pick the two largest 2-D arrays if names were unhelpful.
    if sample_key is None or target_key is None:
        twod = [k for k in keys if getattr(data[k], "ndim", 0) == 2]
        twod.sort(key=lambda k: data[k].size, reverse=True)
        if len(twod) >= 2:
            sample_key = sample_key or twod[0]
            target_key = target_key or twod[1]

    if sample_key is None or target_key is None:
        raise KeyError(
            f"Could not identify sample/target arrays in {npz_path}. "
            f"Keys present: {keys}. Re-run with --inspect."
        )

    samples = np.asarray(data[sample_key], dtype=float)
    targets = np.asarray(data[target_key], dtype=float)

    # Ensure (N, F) orientation with F small relative to N.
    if samples.shape[0] < samples.shape[1]:
        samples = samples.T
    if targets.shape[0] < targets.shape[1]:
        targets = targets.T

    return samples, targets, labels, sample_key, target_key


def feature_kind(label):
    """Return 'bond' | 'angle' | 'torsion' | 'trans' | 'extrot' from a label."""
    l = label.lower()
    if l.startswith("translation"):
        return "trans"
    if l.startswith("rotation"):
        return "extrot"
    if "bond" in l:
        return "bond"
    if "dihedral" in l or "torsion" in l:
        return "torsion"
    if "angle" in l:
        return "angle"
    return "other"


def parse_label(label):
    """Parse a DOF label into (kind, atom_string, index_string).

    Examples:
        "Bond O-C"                    -> ("bond", "O–C", "")
        "Angle N-CA-C (1-6-4)"        -> ("angle", "N–CA–C", "1-6-4")
        "Torsion HA-CA-C-O (7-6-4-5)" -> ("torsion", "HA–CA–C–O", "7-6-4-5")
    """
    kind = feature_kind(label)

    # Extract atom names between kind and optional parenthetical index
    # Pattern: "Kind ATOMS (indices)" or "Kind ATOMS"
    match = re.match(r'(?:Bond|Angle|Torsion|translation|rotation)\s+([A-Za-z0-9\-]+)(?:\s*\(([0-9\-]+)\))?',
                     label, re.IGNORECASE)
    if match:
        atoms = match.group(1)
        indices = match.group(2) or ""
        # Replace ASCII hyphen with en-dash for publication quality
        atoms_formatted = atoms.replace("-", "–")
        return kind, atoms_formatted, indices

    # Fallback for external DOF or unrecognized format
    return kind, label, ""


def _wrap_torsions(values):
    """Map torsion values into the canonical interval [-pi, pi]."""
    return np.mod(values + np.pi, 2 * np.pi) - np.pi


def panel_range(md, flow, kind, pad=0.06, tail=1e-3, max_expand=1.6):
    """x-limits anchored on the MD support.

    Torsions keep the full periodic domain. Everything else uses the MD range
    widened by `pad`, then widened further to show flow drift -- but only out to
    the (1-tail) central quantile of the flow and never beyond `max_expand`
    times the MD span. Without both guards, a few hundred extreme flow samples
    (0.01 % of 1e6) collapse the physical distribution into a single bin.
    """
    if kind == "torsion":
        return -np.pi, np.pi
    lo, hi = float(md.min()), float(md.max())
    span = hi - lo
    lo -= pad * span
    hi += pad * span
    q_lo, q_hi = np.quantile(flow, [tail, 1.0 - tail])
    lo = min(lo, float(q_lo))
    hi = max(hi, float(q_hi))
    cap = max_expand * span
    if hi - lo > cap:                       # keep the panel readable
        mid = 0.5 * (md.min() + md.max())
        lo, hi = mid - 0.5 * cap, mid + 0.5 * cap
    return lo, hi


def js_distance_clipped(md, flow, bins, periodic=False):
    """JSD on a shared grid; out-of-range mass is clipped into the edge bins so
    it is counted as disagreement rather than dropped."""
    if periodic:
        md, flow = _wrap_torsions(md), _wrap_torsions(flow)
    lo, hi = bins[0], bins[-1]
    p, _ = np.histogram(np.clip(md, lo, hi), bins=bins)
    q, _ = np.histogram(np.clip(flow, lo, hi), bins=bins)
    if p.sum() == 0 or q.sum() == 0:
        return np.nan
    return float(jensenshannon(p / p.sum(), q / q.sum(), base=2))


def dof_list(labels, bat_path):
    """DOFs in display order: dicts with column, class, kind (sub-label key) and name."""
    with open(bat_path, "rb") as f:
        bat = pickle.load(f)
    prim = list(bat._primary_torsion_indices)
    tor_names = ["–".join(a.name for a in t.atoms) for t in bat._torsions]
    out = []
    for i, lab in enumerate(labels):
        k = feature_kind(lab)
        if k in ("trans", "extrot"):
            out.append(dict(col=i, cls="external", kind=k, name=EXT_NAME[lab]))
        elif k == "torsion":
            atoms = parse_label(lab)[1]
            j = tor_names.index(atoms)
            kind = "primary" if prim[j] == j else "offset"
            out.append(dict(col=i, cls="torsion", kind=kind,
                            name=("Δ" if kind == "offset" else "") + atoms,
                            ref=tor_names[prim[j]] if kind == "offset" else None))
        else:
            out.append(dict(col=i, cls=k, kind=k, name=parse_label(lab)[1]))
    rank = {"external": 0, "bond": 1, "angle": 2, "torsion": 3}
    sub = {"trans": 0, "extrot": 1, "primary": 0, "offset": 1}
    return sorted(out, key=lambda d: (rank[d["cls"]], sub.get(d["kind"], 0), d["col"]))


def circ_center(v):
    mu = np.angle(np.exp(1j * v).mean())
    return _wrap_torsions(v - mu) + mu, mu


def rows_of(dofs, ncols):
    """Row blocks per class; a class longer than ncols is split into balanced rows."""
    rows = []
    for cls in ("external", "bond", "angle", "torsion"):
        items = [d for d in dofs if d["cls"] == cls]
        if not items:
            continue
        nr = -(-len(items) // ncols)
        per = -(-len(items) // nr)
        for s in range(0, len(items), per):
            rows.append((cls, items[s:s + per]))
    return rows
