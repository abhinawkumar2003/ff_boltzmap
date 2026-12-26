"""
ess_tools.py
============
Effective-sample-size (ESS) and importance-sampling diagnostics for
BoltzMap CG->AA backmapping.

Provenance
----------
Ported from ff-self-assembly ``md_steps/june9_26/rosenbluth/ess_tools.py``
(md5 2291dc7d68818079f456b05659966cd8, 17,555 B, 2026-08-12), the copy behind
Table 1, Fig 8 and the verified BoltzMap_paper_repro figures. The Kish ESS,
clipping and weight functions (``beta_from_temperature`` through
``compute_ess``) are unchanged from that file. A diverging, older copy in
gg-backmap (``ess_frac`` against the finite count) is NOT this module and must
not be used.

The Pareto-smoothed importance sampling (PSIS) k-hat diagnostic of the
original (``_gpdfit``, ``_gpinv``, ``psislw`` and the ``compute_khat`` option)
was removed: k-hat is not reported in the paper.

Added in the deposit's boltzmap package (section "per-frame normalisation"
near the end): ``per_frame_normalised_weights``, ``per_frame_ess``,
``combined_ess`` and ``ladder_log_weights``. They implement the
per-configuration normalisation derived in the deposit's
docs/methods_notes.md: frames mapped from all-atom MD are already distributed
as p(R), so candidate weights are normalised within each frame and frames are
averaged uniformly; pooling the weights across frames would count the
per-frame normaliser Z(R) twice.

The backmapping module (`MolBackmapping.__call__`) returns, per frame,

    decoded_log_probs = sum_i ( log(M) - log W_i )   =   - sum_i log(W_i / M)

where W_i is the per-bead Rosenbluth factor and M = n_rosenbluth.  Your target
importance weight is

    log w = -beta * U_phys + sum_i log(W_i / M)
          = -beta * U_phys - decoded_log_probs                (default here)

So the ONLY convention you normally need to touch is `logprob_sign` in
`assemble_log_weights` (default -1.0, matching the sign above).

Typical usage
-------------
    import ess_tools as ess

    # coords: (N_frames, N_atoms, 3) in Angstrom ; log_probs: (N_frames,)
    coords, log_probs = backmap_from_cg_coords(...)

    # (a) if you already have physical energies (kJ/mol):
    diag = ess.compute_ess(coords, log_probs, u_phys=U_kJ, temperature=300.0)

    # (b) or let it evaluate energies through an OpenMM Context you built:
    diag = ess.compute_ess(coords, log_probs, context=ctx, temperature=300.0)

    print(diag["ess"], diag["ess_frac"], diag["ess_clipped"])

    # molecule-level selection: lam is (K candidates, N frames)
    ess.combined_ess(lam)          # N x harmonic mean of the per-frame ESS

Everything downstream (clipping percentile, temperature, sign convention) is a
keyword argument, so you can sweep them without editing this file.
"""

import warnings as _warnings

import numpy as np
from scipy import special as _sp

# Boltzmann constant in kJ/mol/K (OpenMM energies are in kJ/mol by default)
_KB_KJ = 0.008314462618


# --------------------------------------------------------------------------- #
#  weight assembly
# --------------------------------------------------------------------------- #
def beta_from_temperature(temperature):
    """1 / (k_B T) in mol/kJ."""
    return 1.0 / (_KB_KJ * float(temperature))


def assemble_log_weights(
    u_phys,
    decoded_log_probs,
    temperature=300.0,
    beta=None,
    energy_unit="kJ/mol",
    logprob_sign=-1.0,
    subtract_max=True,
):
    """
    Assemble unnormalized log importance weights.

        log w = -beta * U_phys + logprob_sign * decoded_log_probs

    Parameters
    ----------
    u_phys : (N,) array
        Physical potential energy per frame.
    decoded_log_probs : (N,) array
        The `decoded_log_probs` returned by MolBackmapping (= -sum_i log(W_i/M)).
    temperature : float
        Temperature in Kelvin (used only if `beta` is None).
    beta : float or None
        Inverse temperature in mol/kJ. Overrides `temperature` if given.
    energy_unit : {"kJ/mol", "kcal/mol"}
        Unit of `u_phys`; converted to kJ/mol internally.
    logprob_sign : float
        +1 or -1. Default -1 matches log w = -beta U - decoded_log_probs.
    subtract_max : bool
        Shift so max finite log-weight is 0 (numerical hygiene, does not
        change ESS or normalized weights).
    """
    u = np.asarray(u_phys, dtype=np.float64).ravel()
    lp = np.asarray(decoded_log_probs, dtype=np.float64).ravel()
    if u.shape != lp.shape:
        raise ValueError(
            f"u_phys {u.shape} and decoded_log_probs {lp.shape} must match."
        )

    if energy_unit.lower() in ("kcal/mol", "kcal"):
        u = u * 4.184
    elif energy_unit.lower() not in ("kj/mol", "kj"):
        raise ValueError("energy_unit must be 'kJ/mol' or 'kcal/mol'.")

    if beta is None:
        beta = beta_from_temperature(temperature)

    log_w = -beta * u + logprob_sign * lp

    if subtract_max:
        finite = np.isfinite(log_w)
        if np.any(finite):
            log_w = log_w - np.max(log_w[finite])
    return log_w


# --------------------------------------------------------------------------- #
#  core ESS
# --------------------------------------------------------------------------- #
def kish_ess(log_w):
    """
    Kish effective sample size from log weights (numerically stable):

        ESS = ( sum w )^2 / sum(w^2)
            = exp( 2*logsumexp(lw) - logsumexp(2*lw) )

    Non-finite log-weights are dropped.
    """
    lw = np.asarray(log_w, dtype=np.float64).ravel()
    lw = lw[np.isfinite(lw)]
    if lw.size == 0:
        return 0.0
    num = 2.0 * _sp.logsumexp(lw)
    den = _sp.logsumexp(2.0 * lw)
    return float(np.exp(num - den))


def clip_log_weights(log_w, percentile=99.0):
    """Cap log weights at a given upper percentile (returns a copy)."""
    lw = np.asarray(log_w, dtype=np.float64).copy()
    finite = np.isfinite(lw)
    if not np.any(finite):
        return lw
    cap = np.percentile(lw[finite], percentile)
    lw[lw > cap] = cap
    return lw


def normalized_weights(log_w):
    """Self-normalized weights that sum to 1 (non-finite -> 0)."""
    lw = np.asarray(log_w, dtype=np.float64).ravel().copy()
    finite = np.isfinite(lw)
    if not np.any(finite):
        return np.zeros_like(lw)
    lw[~finite] = -np.inf
    lw = lw - _sp.logsumexp(lw[finite])
    return np.exp(lw)


# --------------------------------------------------------------------------- #
#  one-call diagnostics
# --------------------------------------------------------------------------- #
def ess_diagnostics(log_w, clip_percentile=99.0):
    """
    Bundle of IS diagnostics from log weights.

    Returns a dict with:
        n, n_total          : total number of proposal draws (ALL of them)
        n_nan               : draws whose log-weight is NaN -- unusable, no information
        n_zero_weight       : draws with log_w = -inf -- VALID draws that happen to weigh 0
        n_finite            : draws with a finite log-weight
        ess, ess_frac       : raw Kish ESS and ESS/n_total
        ess_frac_valid      : ESS/(n_total - n_nan), i.e. conditional on a usable draw
        max_weight_frac     : largest normalized weight (1.0 == one frame owns everything)
        ess_clipped, ...    : ESS after percentile clipping (if clip_percentile set)
    """
    lw = np.asarray(log_w, dtype=np.float64).ravel()
    n_total = int(lw.size)
    n_nan = int(np.sum(np.isnan(lw)))
    n_zero_weight = int(np.sum(np.isneginf(lw)))
    n_finite = int(np.sum(np.isfinite(lw)))
    n_valid = n_total - n_nan

    # NaN and -inf are NOT the same thing and must not share a denominator.
    #   NaN   -> the draw failed; you paid for it and learned nothing.
    #   -inf  -> a perfectly good draw that happens to carry zero weight (e.g. OpenMM returned
    #            +inf energy for a ruptured molecule). It belongs in the denominator.
    # This used to be `n = sum(isfinite(lw))`, which dropped both: a run with 4 of 10 frames
    # NaN reported ess/6 as its efficiency, a 1.667x inflation, with nothing recording the drop.
    # Bucketing -inf with NaN would reintroduce exactly that inflation for zero-weight draws,
    # so ess_frac_valid excludes only NaN.
    out = {"n": n_total, "n_total": n_total, "n_nan": n_nan,
           "n_zero_weight": n_zero_weight, "n_finite": n_finite,
           "n_nonfinite": n_total - n_finite}
    if n_nan:
        _warnings.warn(
            "%i of %i log-weights are NaN and carry no information. ess_frac is reported "
            "against n_total=%i; ess_frac_valid conditions on the %i usable draws. "
            "(%i further draws are -inf, i.e. valid but zero-weight, and are NOT excluded.)"
            % (n_nan, n_total, n_total, n_valid, n_zero_weight),
            RuntimeWarning, stacklevel=2)

    ess = kish_ess(lw)
    out["ess"] = ess
    out["ess_frac"] = ess / n_total if n_total else 0.0
    out["ess_frac_valid"] = ess / n_valid if n_valid else 0.0
    out["ess_frac_finite"] = out["ess_frac_valid"]   # backward-compatible alias

    w = normalized_weights(lw)
    out["max_weight_frac"] = float(np.max(w)) if n_valid else 0.0

    if clip_percentile is not None:
        lwc = clip_log_weights(lw, clip_percentile)
        out["clip_percentile"] = clip_percentile
        out["ess_clipped"] = kish_ess(lwc)
        out["ess_frac_clipped"] = out["ess_clipped"] / n_total if n_total else 0.0
        out["ess_frac_clipped_valid"] = out["ess_clipped"] / n_valid if n_valid else 0.0

    return out


# --------------------------------------------------------------------------- #
#  OpenMM energy evaluation (optional convenience)
# --------------------------------------------------------------------------- #
def potential_energies(coords, context, coords_in_angstrom=True):
    """
    Evaluate physical potential energy (kJ/mol) for each frame using a
    pre-built OpenMM Context (build it however you like: prmtop + GBn2,
    ForceField, etc.).

    coords : (N_frames, N_atoms, 3)
    """
    from openmm import unit

    coords = np.asarray(coords, dtype=np.float64)
    if coords.ndim != 3 or coords.shape[-1] != 3:
        raise ValueError("coords must be (N_frames, N_atoms, 3).")
    scale = 0.1 if coords_in_angstrom else 1.0  # Angstrom -> nm

    energies = np.empty(coords.shape[0], dtype=np.float64)
    for f in range(coords.shape[0]):
        context.setPositions((coords[f] * scale) * unit.nanometer)
        state = context.getState(getEnergy=True)
        energies[f] = state.getPotentialEnergy().value_in_unit(
            unit.kilojoule_per_mole
        )
    return energies


def make_context_from_prmtop(
    prmtop_file, implicit_solvent="GBn2", nonbonded_cutoff_nm=None, platform=None
):
    """
    Convenience Context builder for an Amber prmtop with implicit solvent.
    Matches the ff15ipq + GBn2 / OpenMM setup. Returns an OpenMM Context.
    """
    from openmm import app, unit, Platform, VerletIntegrator

    gb_map = {
        "GBn2": app.GBn2,
        "GBn": app.GBn,
        "OBC1": app.OBC1,
        "OBC2": app.OBC2,
        "HCT": app.HCT,
        None: None,
        "none": None,
    }
    if implicit_solvent not in gb_map:
        raise ValueError(f"implicit_solvent must be one of {list(gb_map)}")

    prm = app.AmberPrmtopFile(prmtop_file)
    if nonbonded_cutoff_nm is None:
        nb_method = app.NoCutoff
        kw = {}
    else:
        nb_method = app.CutoffNonPeriodic
        kw = {"nonbondedCutoff": nonbonded_cutoff_nm * unit.nanometer}

    system = prm.createSystem(
        implicitSolvent=gb_map[implicit_solvent],
        nonbondedMethod=nb_method,
        constraints=None,
        **kw,
    )
    integrator = VerletIntegrator(1.0 * unit.femtosecond)
    if platform is not None:
        platform = Platform.getPlatformByName(platform)
        context = app.Simulation(prm.topology, system, integrator, platform).context
    else:
        from openmm import Context

        context = Context(system, integrator)
    return context


# --------------------------------------------------------------------------- #
#  top-level: coords + log_probs -> ESS
# --------------------------------------------------------------------------- #
def compute_ess(
    decoded_aa_coords,
    decoded_log_probs,
    u_phys=None,
    context=None,
    temperature=300.0,
    energy_unit="kJ/mol",
    logprob_sign=-1.0,
    coords_in_angstrom=True,
    clip_percentile=99.0,
    return_arrays=True,
):
    """
    End-to-end ESS from a backmapping result.

    Provide EITHER `u_phys` (precomputed potential energies) OR an OpenMM
    `context` to evaluate them from `decoded_aa_coords`.

    Returns the `ess_diagnostics` dict, plus (if return_arrays) `log_w` and
    `u_phys` so you can inspect / plot the weight distribution.
    """
    if u_phys is None:
        if context is None:
            raise ValueError("Provide either u_phys= or context=.")
        u_phys = potential_energies(
            decoded_aa_coords, context, coords_in_angstrom=coords_in_angstrom
        )

    log_w = assemble_log_weights(
        u_phys,
        decoded_log_probs,
        temperature=temperature,
        energy_unit=energy_unit,
        logprob_sign=logprob_sign,
    )
    diag = ess_diagnostics(log_w, clip_percentile=clip_percentile)
    if return_arrays:
        diag["log_w"] = log_w
        diag["u_phys"] = np.asarray(u_phys, dtype=np.float64)
    return diag


# --------------------------------------------------------------------------- #
#  per-frame normalisation (added in the BoltzMap repository)
#
#  Convention: `lam` holds candidate log weights (selection logits) with the
#  K candidates of one CG frame along `axis` (default 0, i.e. shape (K, N), the
#  layout of `log_w_cand` in the molecule-selection *_candidates.npz files).
#  Non-finite entries are zero-weight candidates. A frame whose K entries are
#  all non-finite has no usable candidate: its weights and its ESS are NaN and
#  it is left out of `combined_ess`.
#
#  Method: docs/methods_notes.md, "Per-configuration normalisation" and
#  "Per-configuration and pooled effective sample size".
# --------------------------------------------------------------------------- #
def per_frame_normalised_weights(lam, axis=0):
    """
    Softmax of the candidate log weights within each frame.

        w_bar[j, n] = exp(lam[j, n]) / sum_j' exp(lam[j', n])

    The per-frame normaliser Z(R_n) cancels, so these weights target
    pi(x | R_n) for every frame; averaging f over frames with weight 1/N
    each gives the estimator of docs/methods_notes.md (Eq. "perframe"). The
    weights of every frame sum to 1 and equal the probability with which the
    molecule-level selection step retains candidate j.

    Parameters
    ----------
    lam : array, (K, N) by default
        Candidate log weights; non-finite entries get weight 0.
    axis : int
        Axis that indexes the K candidates of a frame.

    Returns
    -------
    w_bar : float64 array, same shape as `lam`
        Per-frame normalised weights; NaN for frames with no finite entry.
    """
    lw = np.asarray(lam, dtype=np.float64)
    lw = np.where(np.isfinite(lw), lw, -np.inf)
    lse = _sp.logsumexp(lw, axis=axis, keepdims=True)
    with np.errstate(invalid="ignore"):
        return np.exp(lw - lse)


def per_frame_ess(lam, axis=0):
    """
    Kish ESS of the K normalised candidate weights of each frame.

        ESS_n = 1 / sum_j w_bar[j, n]^2          (1 <= ESS_n <= K)

    Free of Z(R) by construction; measures how well the generating procedure
    matches the conditional target pi(x | R_n) (docs/methods_notes.md,
    "Per-configuration and pooled effective sample size").

    Returns
    -------
    ess_n : float64 array, shape of `lam` with `axis` removed
        NaN for frames with no finite candidate weight.
    """
    w = per_frame_normalised_weights(lam, axis=axis)
    return 1.0 / (w ** 2).sum(axis=axis)


def combined_ess(lam, axis=0):
    """
    Effective sample size of all frames together under per-frame normalisation:

        ESS = N x HM(ESS_n) = N^2 / sum_n (1 / ESS_n)

    This is the Kish ESS of the weights w_bar[j, n] / N (each frame carries
    total weight 1/N), so it lies between N and N x K. Derivation:
    docs/methods_notes.md ("Per-configuration and pooled effective sample
    size"). It is NOT the pooled Kish ESS of the molecule-level weights, which
    additionally carries the frame-to-frame spread of ln Z(R) and is computed
    by `kish_ess`.

    Frames with no finite candidate weight are excluded (N counts the rest).
    """
    ess_n = per_frame_ess(lam, axis=axis)
    ess_n = ess_n[np.isfinite(ess_n)]
    if ess_n.size == 0:
        return 0.0
    n = ess_n.size
    return float(n * (n / np.sum(1.0 / ess_n)))


def ladder_log_weights(lam, Ks):
    """
    Molecule-level log weight of a K-candidate selection, for each K in `Ks`:

        ln w'_K = LSE_{j < K} lam[j] - ln K

    computed on the first K rows of `lam` (shape (K_max, N)); the retained
    candidate's own weight drops out (docs/methods_notes.md, Eq. "wprime").
    The K = 1, 16, 64 ladder tiers are the first K columns of the K = 256 pool
    ("nested"). Same arithmetic as ``ladder()`` in
    BoltzMap_figures/recompute_ess_10k_box.py (Table 1, Fig 8): non-finite
    entries are treated as -inf.

    Returns
    -------
    dict K -> (N,) float64 array
    """
    lwm = np.where(np.isfinite(lam), lam, -np.inf)
    return {K: _sp.logsumexp(lwm[:K], axis=0) - np.log(K) for K in Ks}


# --------------------------------------------------------------------------- #
#  self-test on synthetic weights:  python ess_tools.py
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    rng = np.random.default_rng(0)

    def report(name, lw):
        d = ess_diagnostics(lw, clip_percentile=99.0)
        print(
            f"{name:28s}  N={d['n']:5d}  ESS={d['ess']:8.2f}  "
            f"ESS/N={100*d['ess_frac']:6.2f}%  "
            f"ESS_P99/N={100*d['ess_frac_clipped']:6.2f}%  "
            f"wmax={d['max_weight_frac']:.3f}"
        )

    N = 50000
    print("synthetic ESS sanity checks")
    print("-" * 96)
    # perfect overlap: all weights equal -> ESS = N
    report("uniform (perfect overlap)", np.zeros(N))
    # mild lognormal spread
    report("lognormal sigma=1", rng.normal(0, 1, N))
    # heavier spread (poor proposal, like an uncorrected flow)
    report("lognormal sigma=3", rng.normal(0, 3, N))
    # heavy-tailed: a handful of frames dominate
    lw = rng.normal(0, 1, N)
    lw[rng.integers(0, N, 5)] += 25.0
    report("few dominating frames", lw)
    print("-" * 96)
