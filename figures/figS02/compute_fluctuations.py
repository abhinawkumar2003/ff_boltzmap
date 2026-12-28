"""
Compare teacher-forced reconstruction deviations with intrinsic
structural fluctuations obtained from restrained molecular dynamics.

Decoder predictions cover 10,000 coarse-grained configurations.
Restrained MD samples are obtained from 50 configurations, with
200 samples per configuration for each bead.

Atomic deviations account for chemically equivalent ammonium
hydrogens and carboxylate oxygens.
"""

import itertools
import json
import os
import warnings
from pathlib import Path

import MDAnalysis as mda
import numpy as np
from scipy import stats

import mapping
import md

ROOT = Path(__file__).resolve().parents[2]
DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

FIG3 = ROOT / "outputs" / "fig03"
OUT = ROOT / "outputs" / "figS02"
OUT.mkdir(parents=True, exist_ok=True)

PDB_FILE = DATA / "topology" / "FF_emin.pdb"
SHARDS = DATA / "md" / "ideal_decoder_restrained_10k"


CYC3 = [(0, 1, 2), (1, 2, 0), (2, 0, 1)]


SWAP2 = [(0, 1), (1, 0)]


def match(P, R, equiv):
    """Least-squares relabelling of P (..., n, 3) onto R (n, 3) within each equivalent set.
    Returns (matched P, index of the chosen permutation per sample for each set)."""
    P = np.array(P, dtype=np.float64, copy=True)
    chosen = []
    for g, perms in equiv:
        g = np.asarray(g)
        ssd = np.stack([((P[..., g[list(pm)], :] - R[g]) ** 2).sum((-1, -2)) for pm in perms], -1)
        best = ssd.argmin(-1)
        newg = np.empty(P.shape[:-2] + (len(g), 3))
        for k, pm in enumerate(perms):
            sel = best == k
            newg[sel] = P[sel][..., g[list(pm)], :]
        P[..., g, :] = newg
        chosen.append(best)
    return P, chosen


def dists(P, R, equiv):
    """raw and sym per-atom distances, and whether the best permutation is not the identity."""
    raw = np.linalg.norm(P - R, axis=-1)
    Pm, ch = match(P, R, equiv)
    sym = np.linalg.norm(Pm - R, axis=-1)
    relab = [c != 0 for c in ch]
    return raw, sym, relab


def rawsym(P, R, equiv):
    """Label-matched distances pooled over the allowed relabellings of P: (..., nperm, n)."""
    out = []
    g, perms = equiv[0]
    g = np.asarray(g)
    for pm in perms:
        Q = np.array(P, copy=True)
        Q[..., g, :] = P[..., g[list(pm)], :]
        out.append(np.linalg.norm(Q - R, axis=-1))
    return np.stack(out, -2)


def summ(v):
    v = np.asarray(v).ravel()
    p5, p25, p50, p75, p95 = np.percentile(v, [5, 25, 50, 75, 95])
    return dict(median=p50, mean=v.mean(), sd=v.std(), rms=np.sqrt((v ** 2).mean()),
                p5=p5, p25=p25, p75=p75, p95=p95)


def stat(v, kind):
    v = np.asarray(v).ravel()
    return {"median": np.median(v), "mean": v.mean(), "rms": np.sqrt((v ** 2).mean())}[kind]


KT = 0.008314462618 * 300.0
BLOCK, NBOOT = 500, 2000
RNG = np.random.default_rng(20261112)
BEADS = ("BB_n", "SC1_n", "SC2_n", "SC3_n", "BB_c", "SC1_c", "SC2_c", "SC3_c")
PDB = {b: f"multi_model_output_{b.replace('_', '').lower()}.pdb" for b in BEADS}


def load_shards(shards_dir):
    """Load and combine restrained MD trajectories."""

    files = sorted(Path(shards_dir).glob("shard*.npz"))

    if not files:
        raise FileNotFoundError(
            f"No MD shards found in {shards_dir}"
        )

    keys = (
        "bead", "frame", "X", "U", "Urest",
        "U0", "shift0", "frozen_dev"
    )

    arrays = {key: [] for key in keys}
    settings = set()

    for file in files:
        with np.load(file) as z:
            settings.add((
                int(z["settle"]),
                int(z["every"]),
                int(z["nsamp"])
            ))

            for key in keys:
                arrays[key].append(z[key])

    if len(settings) != 1:
        raise ValueError("Inconsistent MD sampling parameters")

    data = {
        key: np.concatenate(values)
        for key, values in arrays.items()
    }

    beads = (
        "BB_n", "SC1_n", "SC2_n", "SC3_n",
        "BB_c", "SC1_c", "SC2_c", "SC3_c"
    )

    expected = {
        (bead, frame)
        for bead in beads
        for frame in range(0, 10000, 200)
    }

    observed = list(zip(data["bead"], data["frame"]))

    if len(observed) != len(expected) or set(observed) != expected:
        raise ValueError("Incomplete or duplicated bead-frame combinations")

    if not np.isfinite(data["X"]).all():
        raise ValueError("Non-finite MD coordinates")

    print(f"MD input directory: {shards_dir}")
    print(f"MD shards: {len(files)}")
    print(f"Bead-frame combinations: {len(observed)}")
    print(f"Samples per configuration: {data['X'].shape[1]}")

    return data


def boot_ratio_block(dec, md_, kind):
    """CI of stat(dec)/stat(md): decoder frames resampled in blocks of BLOCK, MD frames singly."""
    nb = len(dec) // BLOCK
    blocks = np.asarray(dec)[:nb * BLOCK].reshape(nb, BLOCK)
    r = np.empty(NBOOT)
    for b in range(NBOOT):
        d = blocks[RNG.integers(0, nb, nb)]
        m = md_[RNG.integers(0, len(md_), len(md_))]
        r[b] = stat(d, kind) / stat(m, kind)
    return np.percentile(r, [2.5, 97.5])


def boot_stat_block(dec, kind):
    nb = len(dec) // BLOCK
    blocks = np.asarray(dec)[:nb * BLOCK].reshape(nb, BLOCK)
    return np.percentile([stat(blocks[RNG.integers(0, nb, nb)], kind) for _ in range(NBOOT)], [2.5, 97.5])


def boot_md(md_, kind):
    """CI of stat(md): MD frames (rows, each with its samples) resampled singly."""
    md_ = np.asarray(md_).reshape(len(md_), -1)
    return np.percentile([stat(md_[RNG.integers(0, len(md_), len(md_))], kind) for _ in range(NBOOT)],
                         [2.5, 97.5])


def boot_frac_block(flag):
    nb = len(flag) // BLOCK
    blocks = np.asarray(flag, float)[:nb * BLOCK].reshape(nb, BLOCK)
    return np.percentile([blocks[RNG.integers(0, nb, nb)].mean() for _ in range(NBOOT)], [2.5, 97.5])


def top_share(v, q=0.01):
    """Share of sum(v^2) carried by the largest fraction q of the values."""
    s = np.sort(np.ravel(v) ** 2)[::-1]
    return float(s[:max(1, int(round(q * len(s))))].sum() / s.sum())


def conv(o):
    if isinstance(o, dict):
        return {k: conv(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [conv(v) for v in o]
    if isinstance(o, (np.floating, np.integer, np.bool_)):
        return o.item()
    return o


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Calculate intrinsic atomic fluctuations."
    )

    parser.add_argument(
        "--shards-dir",
        type=Path,
        default=DATA / "md" / "ideal_decoder_restrained_10k",
        help="Directory containing restrained MD shards"
    )

    args = parser.parse_args()

    S = load_shards(args.shards_dir)
    bead, frame = S["bead"], S["frame"]
    NS = S["X"].shape[1]
    uni = mda.Universe(str(PDB_FILE), str(FIG3 / "ref_stride5_10k.nc"))
    X = np.array([uni.atoms.positions.astype(np.float64) for _ in uni.trajectory])
    nf = len(X)
    resid = uni.atoms.resids
    _, system, _, groups = md.restrained_system(str(PDB_FILE))
    mass = md.system_masses(system)
    R_all = mapping.map_trajectory(X, groups, mass)
    ins = json.loads((FIG3 / "pdb" / "insert_all.json").read_text())

    lines, res, figd = [], {}, {}

    def out(s=""):
        lines.append(s)
        print(s, flush=True)

    out(f"reference {nf} frames; MD {len(np.unique(frame))} frames x {NS} samples; block bootstrap "
        f"{BLOCK} decoder frames ({nf // BLOCK} blocks), {NBOOT} resamples")
    for k, b in enumerate(BEADS):
        sel = np.where(bead == b)[0]
        if sel.size == 0:
            out(f"\n===== {b}: no MD runs, skipped")
            continue
        sel = sel[np.argsort(frame[sel])]
        F = frame[sel]
        A = sorted(groups[k])
        nm = ["H1" if (resid[i] == 1 and uni.atoms.names[i] == "H") else uni.atoms.names[i] for i in A]
        if b == "BB_n":
            eq = [([nm.index(a) for a in ("H1", "H2", "H3")], CYC3)]
        elif b == "BB_c":
            eq = [([nm.index(a) for a in ("O", "OXT")], SWAP2)]
        else:
            eq = []
        eqset = set(eq[0][0]) if eq else set()
        XS = S["X"][sel].astype(np.float64)
        U, Ur, U0 = S["U"][sel], S["Urest"][sel], S["U0"][sel]
        r = {"frames": F.tolist(), "atoms_index": A, "names": nm,
             "failed_runs": int(np.isnan(U).any(1).sum()),
             "max_frozen_drift_A": float(np.nanmax(S["frozen_dev"][sel])) if k > 0 else None,   # k = 0: none frozen
             "max_start_shift_A": float(np.nanmax(S["shift0"][sel]))}

        com = np.stack([np.stack([mapping.bead_coms(x, groups, mass) for x in run]) for run in XS])
        dcom = np.linalg.norm(com - R_all[F][:, None], axis=-1)
        dcom_md = dcom[..., k]
        pit = np.array([(U[i] < U0[i]).mean() for i in range(len(sel))])
        quint = np.histogram(pit, bins=np.linspace(0, 1, 6))[0]
        z = (U0 - U.mean(1)) / U.std(1)
        ndof = 3 * (8 - k)
        r["checks"] = dict(
            com_dev_median=np.median(dcom_md), com_dev_p95=np.percentile(dcom_md, 95),
            restrained_beads_p99=np.percentile(dcom[..., k:], 99),
            restraint_energy=np.nanmean(Ur), restraint_energy_expected=ndof * KT / 2,
            pit_quintiles=quint.tolist(), pit_chi2_p=stats.chisquare(quint).pvalue,
            pit_ks_p=stats.kstest(pit, "uniform").pvalue, z_mean=z.mean(), z_sd=z.std(ddof=1),
            U_sd_within_run=np.median(U.std(1)))
        c = r["checks"]
        out(f"\n===== {b} (bead {k}; {len(sel)} frames x {NS} samples; failed {r['failed_runs']}; "
            + (f"frozen drift {r['max_frozen_drift_A']:.1e} A) =====" if k > 0 else "nothing frozen) ====="))
        out(f"restraint: bead COM dev median {c['com_dev_median']:.4f} A, p95 {c['com_dev_p95']:.4f}; "
            f"energy {c['restraint_energy']:.1f} kJ/mol (equipartition {c['restraint_energy_expected']:.1f}); "
            f"PIT quintiles {quint.tolist()} chi2 p {c['pit_chi2_p']:.2f} KS p {c['pit_ks_p']:.2f}; "
            f"z mean {c['z_mean']:+.2f} sd {c['z_sd']:.2f}")

        Rf = X[F][:, A]
        P = XS[:, :, A]
        if eq:
            md_raw = np.stack([dists(P[q], Rf[q], eq)[0] for q in range(len(F))])
            md_sym = np.stack([dists(P[q], Rf[q], eq)[1] for q in range(len(F))])
            md_rs = np.stack([rawsym(P[q], Rf[q], eq) for q in range(len(F))]).reshape(len(F), -1, len(A))
        else:
            md_raw = np.linalg.norm(P - Rf[:, None], axis=-1)
            md_sym, md_rs = md_raw, md_raw
        pred = mda.Universe(str(FIG3 / "pdb" / PDB[b]))
        assert len(pred.trajectory) == nf
        Pd = np.array([pred.atoms.positions.astype(np.float64)[A] for _ in pred.trajectory])
        Rd = X[:, A]
        dec_raw = np.linalg.norm(Pd - Rd, axis=-1)
        dec_sym = np.stack([dists(Pd[f], Rd[f], eq)[1] for f in range(nf)]) if eq else dec_raw
        w = mass[A] / mass[A].sum()
        com_dec = np.linalg.norm(((Pd - Rd) * w[None, :, None]).sum(1), axis=-1)
        tag = PDB[b][len("multi_model_output_"):-4]
        cr = abs(np.sqrt((dec_raw ** 2).mean()) - ins["beads"][tag]["rmsd_bead_A"])
        out(f"cross-check vs insert_all.json bead RMSD (before PDB rounding): |diff| {cr:.1e} A")
        r["com"] = dict(md=summ(dcom_md), decoder_all=summ(com_dec), decoder_md_frames=summ(com_dec[F]),
                        decoder_rms_ci=boot_stat_block(com_dec, "rms").tolist(),
                        decoder_median_ci=boot_stat_block(com_dec, "median").tolist())
        out(f"bead COM deviation: ideal 0 (restraint-limited MD median {np.median(dcom_md):.4f} A); decoder median "
            f"{np.median(com_dec):.3f} A, mean {com_dec.mean():.3f}, RMS {np.sqrt((com_dec ** 2).mean()):.3f} "
            f"[{r['com']['decoder_rms_ci'][0]:.3f},{r['com']['decoder_rms_ci'][1]:.3f}], p95 {np.percentile(com_dec, 95):.3f}")

        out(f"{'atom':5s} {'kind':4s} | {'ideal med':>9s} {'rms':>6s} | {'dec med':>7s} {'rms':>6s} | "
            f"{'med ratio [95% CI]':>20s} {'mean ratio':>17s} {'rms ratio':>17s} | {'>p95':>5s} {'pct KS p':>8s}")
        atoms = {}
        for j, a in enumerate(nm):
            atoms[a] = {}
            kinds = [("sym", md_sym[..., j], dec_sym[:, j])]
            if j in eqset:
                kinds.append(("raw", md_rs[..., j], dec_raw[:, j]))
            for kind, m, d in kinds:
                ms, ds = summ(m), summ(d)
                ms["p99"] = float(np.percentile(np.ravel(m), 99))
                ci = {s: boot_ratio_block(d, m, s) for s in ("median", "mean", "rms")}
                mm_ = m.reshape(len(F), -1)
                pct = np.array([(mm_[q] < d[F[q]]).mean() for q in range(len(F))])
                e = dict(ideal=ms, decoder=ds, decoder_rms_ci=boot_stat_block(d, "rms").tolist(),
                         decoder_median_ci=boot_stat_block(d, "median").tolist(),
                         ideal_rms_ci=boot_md(m, "rms").tolist(), ideal_median_ci=boot_md(m, "median").tolist(),
                         decoder_top1pct_share=top_share(d), ideal_top1pct_share=top_share(m),
                         decoder_rms_drop_worst=float(np.sqrt(np.sort(d ** 2)[:-1].mean())),
                         ratio_median=ds["median"] / ms["median"], ratio_median_ci=ci["median"].tolist(),
                         ratio_mean=ds["mean"] / ms["mean"], ratio_mean_ci=ci["mean"].tolist(),
                         ratio_rms=ds["rms"] / ms["rms"], ratio_rms_ci=ci["rms"].tolist(),
                         frac_above_ideal_p95=float((d > ms["p95"]).mean()),
                         frac_above_ideal_p99=float((d > ms["p99"]).mean()),
                         percentile_mean=float(pct.mean()), percentile_ks_p=float(stats.kstest(pct, "uniform").pvalue))
                atoms[a][kind] = e
                out(f"{a:5s} {kind:4s} | {ms['median']:9.3f} {ms['rms']:6.3f} | {ds['median']:7.3f} {ds['rms']:6.3f} | "
                    f"{e['ratio_median']:5.2f} [{ci['median'][0]:.2f},{ci['median'][1]:.2f}]  "
                    f"{e['ratio_mean']:5.2f} [{ci['mean'][0]:.2f},{ci['mean'][1]:.2f}] {e['ratio_rms']:5.2f} "
                    f"[{ci['rms'][0]:.2f},{ci['rms'][1]:.2f}] | {e['frac_above_ideal_p95']:5.3f} {e['percentile_ks_p']:8.3f}")
            if j not in eqset:
                mu = P[:, :, j].mean(1)
                trc = ((P[:, :, j] - mu[:, None]) ** 2).sum(-1).mean(1)
                atoms[a]["typicality"] = float((((mu - Rf[:, j]) ** 2).sum(-1)).mean() / trc.mean())
        typ = {a: v["typicality"] for a, v in atoms.items() if "typicality" in v}
        out("typicality |<x_MD>-x_ref|^2 / trCov (~1): " + ", ".join(f"{a} {v:.2f}" for a, v in typ.items()))
        heavy = [j for j, a in enumerate(nm) if not a.startswith("H") and j not in eqset]
        bad = (dec_sym[:, heavy] > 1.0).any(1)
        bad_md = (md_sym[:, :, heavy] > 1.0).any(-1).mean()
        r["decoder_frames_heavy_gt_1A"] = int(bad.sum())
        r["decoder_frames_heavy_gt_1A_frac_ci"] = boot_frac_block(bad).tolist()
        r["decoder_frames_heavy_gt_1A_list"] = np.where(bad)[0].tolist()
        r["ideal_samples_heavy_gt_1A_frac"] = float(bad_md)
        hv = dec_sym[:, heavy]
        r["decoder_heavy_top1pct_share"] = top_share(hv.max(1))
        out(f"frames with a non-equivalent heavy atom > 1 A off: decoder {int(bad.sum())}/{nf} "
            f"({100 * bad.mean():.2f}% [{100 * r['decoder_frames_heavy_gt_1A_frac_ci'][0]:.2f},"
            f"{100 * r['decoder_frames_heavy_gt_1A_frac_ci'][1]:.2f}]), ideal {bad_md:.4f} of samples")
        out("worst 1% of frames, share of summed d^2 (decoder | ideal): " + ", ".join(
            f"{a} {atoms[a]['sym']['decoder_top1pct_share']:.2f}|{atoms[a]['sym']['ideal_top1pct_share']:.2f}"
            for j, a in enumerate(nm) if j in heavy))
        fig_kind = lambda a: "raw" if "raw" in atoms[a] else "sym"     # Fig 3 plots the label-matched d
        out("Fig 3 RMS without the single worst frame (with it): " + ", ".join(
            f"{a} {atoms[a][fig_kind(a)]['decoder_rms_drop_worst']:.3f} ({atoms[a][fig_kind(a)]['decoder']['rms']:.3f})"
            for a in nm))
        r["atoms"] = atoms
        res[b] = r
        figd[b] = dict(names=np.array(nm), eq=np.array(sorted(eqset), int), md_sym=md_sym, md_rs=md_rs,
                       dec_sym=dec_sym, dec_raw=dec_raw, com_md=dcom_md, com_dec=com_dec)

    (OUT / "results_10k.json").write_text(json.dumps(conv(res), indent=1))
    (OUT / "table_10k.txt").write_text("\n".join(lines) + "\n")
    np.savez_compressed(OUT / "fig_10k_data.npz", **{f"{b}__{k}": np.asarray(v) for b, d in figd.items()
                                                     for k, v in d.items()})
    print("\nwrote results_10k.json, table_10k.txt, fig_10k_data.npz")


if __name__ == "__main__":
    main()
