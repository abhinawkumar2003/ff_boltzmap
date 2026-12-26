"""
Make Tables S1 and S2: the dimensions, parameter counts and training
settings of the six bead-specific decoders.

Every number is read from the trained models, their training histories,
the BAT pickles, the training code or the reference trajectory:

Table S1 (per decoder)
    target coordinates   BAT pickles (data/models/june9_26/*_bat_object.pkl):
                         bonds, angles and torsions of the placed atoms,
                         without the bonds to hydrogen, plus the 9 root
                         coordinates of BB_N
    network dimensions   the decoder built by full_backmap_com_penalty.load_model
    parameters           the same decoder with its checkpoint loaded; "free"
                         excludes the weights that the autoregressive (MADE)
                         masks fix at zero

Table S2
    shared settings      train_and_analyze.py (each value is checked against
                         the line of code that sets it) and the environment
    records              one record per molecule and frame of the 120-molecule
                         reference trajectory; every tenth molecule file is held
                         out for validation (train_and_analyze.py); SC2 and SC3
                         train on both residues
    steps per epoch      Adam iterations stored in the checkpoint / best epoch
    best epoch           epoch of the lowest validation loss in the history

If the archived values are present (data/analysis/tables_s1_s2/), every
value is compared with them.

Outputs (outputs/tableS1_S2/): table_s1.md, table_s2.md, tables.json
"""

import json
import os
import pickle
import re
import sys
import warnings
from pathlib import Path

import netCDF4
import numpy as np

warnings.filterwarnings("ignore")

import tensorflow as tf
import tensorflow_probability as tfp

import full_backmap_com_penalty
import prep_inputs


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "tableS1_S2"

MODELS = DATA / "models" / "june9_26"

ARCHIVE = DATA / "analysis" / "tables_s1_s2"

# decoder, printed label, BAT pickle(s) of the beads it decodes
DECODERS = [
    ("BB_n", "BB_N", ["BB_n"]),
    ("SC1_n", "SC1_N", ["SC1_n"]),
    ("SC2", "SC2", ["SC2_n", "SC2_c"]),
    ("SC3", "SC3", ["SC3_n", "SC3_c"]),
    ("BB_c", "BB_C", ["BB_c"]),
    ("SC1_c", "SC1_C", ["SC1_c"]),
]

BATCH_SIZE = 64

# Table S2, shared settings: value and the code in train_and_analyze.py that sets it
SHARED = [
    ("Loss function", "Negative log-likelihood", "vaemolsim.losses.LogProbLoss()"),
    ("Optimizer", "Adam", "tf.keras.optimizers.Adam(global_clipnorm=1.0)"),
    ("Gradient clipping", "Global norm 1.0", "tf.keras.optimizers.Adam(global_clipnorm=1.0)"),
    ("Batch size", "64", "ragged_batch(64, drop_remainder=True)"),
    ("Number of epochs", "100", "epochs=100"),
    ("Training-validation split", "90:10 (by molecule)", "if i % 10 == 0:"),
    ("Shuffle buffer size", "10,000", "shuffle(10000, reshuffle_each_iteration=True)"),
    ("Model selection", "Minimum validation loss", "monitor='val_loss',"),
]


# ---------------------------------------------------------------------------
# Table S1
# ---------------------------------------------------------------------------

def target_coordinates(label):
    """Target BAT coordinates of one bead, by kind, and its excluded X-H bonds."""

    with open(MODELS / f"{label}_bat_object.pkl", "rb") as fh:
        bat = pickle.load(fh)

    torsions = [[a.name for a in t] for t in bat._torsions]

    h_inds, non_h_inds, _ = prep_inputs.get_h_bond_info(bat)

    # BAT layout: one bond, one angle and one torsion per placed atom
    kinds = (["bond"] * len(torsions) + ["angle"] * len(torsions)
             + ["torsion"] * len(torsions))

    counts = {"root position": 0, "root angles": 0, "root polar angle": 0,
              "bond": 0, "angle": 0, "torsion": 0}

    if label == "BB_n":
        # the first bead also places its three root atoms: position (3),
        # orientation angles phi and omega (2), polar angle theta (1),
        # two root bonds and one root angle
        counts.update({"root position": 3, "root angles": 2,
                       "root polar angle": 1, "bond": 2, "angle": 1})

    for i in non_h_inds:
        counts[kinds[i]] += 1

    excluded = [f"{torsions[i][0]}-{torsions[i][1]}" for i in h_inds]

    return counts, excluded


def masked_zeros(flow):
    """Weights fixed at zero by the MADE masks of every flow block."""

    zeros = 0

    for bijector in flow.chain.bijectors:
        if isinstance(bijector, tfp.bijectors.MaskedAutoregressiveFlow):
            fn = bijector._bijector_fn
            for name in ("bin_widths", "bin_heights", "knot_slopes"):
                zeros += sum(int(np.sum(~m)) for m in getattr(fn, name)._masks)

    return zeros


def n_params(layer):
    return int(sum(np.prod(w.shape) for w in layer.trainable_weights))


def checkpoint(decoder):
    """Checkpoint path of a decoder."""

    return str(MODELS / f"{decoder}_BAT_decoder" / f"{decoder}_BAT_weights.ckpt")


def decoder_facts(decoder, labels):
    """Table S1 values of one decoder."""

    counts, excluded = target_coordinates(labels[0])

    for other in labels[1:]:
        assert target_coordinates(other)[0] == counts, other

    model = full_backmap_com_penalty.load_model(decoder, "BAT", "true", {},
                                                str(MODELS))

    flow = model.decode_dist.distribution.flow

    D = int(flow.data_dim)

    assert D == sum(counts.values()), (decoder, D, counts)

    P = int(np.sum(flow.periodic_dofs))

    conditioning = {
        b._bijector_fn.conditional_event_shape
        for b in flow.chain.bijectors
        if isinstance(b, tfp.bijectors.MaskedAutoregressiveFlow)
    }

    assert len(conditioning) == 1

    total = n_params(model)

    # the loaded model holds exactly the checkpoint's model values
    reader = tf.train.load_checkpoint(checkpoint(decoder))
    shapes = reader.get_variable_to_shape_map()
    stored = sum(
        int(np.prod(s)) for name, s in shapes.items()
        if not name.startswith(("optimizer/", "save_counter", "_CHECKPOINTABLE"))
    )
    assert stored == total, (decoder, stored, total)

    return {
        "targets": counts,
        "target_dim": D,
        "excluded_XH_bonds": excluded,
        "periodic_dofs": P,
        "made_inputs": D + P,
        "d_embed": int(model.mask_and_embed.embed_fn.embedding_dim),
        "conditioning": int(conditioning.pop()),
        "base_outputs": int(model.decode_dist.distribution.latent_dist.params_size()),
        "params_embedding": n_params(model.mask_and_embed),
        "params_base": n_params(model.decode_dist.mapping),
        "params_flow": n_params(flow),
        "params_total": total,
        "params_free": total - masked_zeros(flow),
    }


# ---------------------------------------------------------------------------
# Table S2
# ---------------------------------------------------------------------------

def shared_settings():
    """Shared training settings, each checked against the training code."""

    source = (ROOT / "train_and_analyze.py").read_text()

    rows = []

    for name, value, code in SHARED:
        assert code in source, f"{name}: {code!r} not found in train_and_analyze.py"
        rows.append((name, value))

    adam = tf.keras.optimizers.Adam(global_clipnorm=1.0).get_config()

    rows[2:2] = [
        ("Learning rate", f"{float(adam['learning_rate']):g}"),
        ("beta_1", f"{adam['beta_1']:g}"),
        ("beta_2", f"{adam['beta_2']:g}"),
        ("epsilon (Adam)", f"{adam['epsilon']:g}"),
    ]

    env = (ROOT / "env_ff_assembly.yaml").read_text()

    commit = re.search(r"vae-mol-sim\.git@([0-9a-f]{7})", env).group(1)

    rows += [
        ("Numerical precision", tf.keras.backend.floatx().capitalize()),
        ("TensorFlow version", ".".join(tf.__version__.split(".")[:2])),
        ("vaemolsim commit", commit),
    ]

    return rows, float(adam["learning_rate"])


def molecules_and_frames():
    """Number of molecules and frames of the 120-molecule reference run."""

    pdb = DATA / "topology" / "box_FF_N120_dens50.0.pdb"

    residues = {
        (line[21], line[22:26])
        for line in open(pdb) if line.startswith(("ATOM", "HETATM"))
    }

    with netCDF4.Dataset(DATA / "reference" / "box120" / "traj.nc") as nc:
        frames = len(nc.dimensions["frame"])

    return len(residues) // 2, frames          # two residues per molecule


def training_facts(decoder, n_labels, n_molecules, n_frames, learning_rate):
    """Table S2 values of one decoder."""

    # one record file per bead label and molecule; every tenth file is held out
    n_files = n_labels * n_molecules
    n_val_files = sum(1 for i in range(n_files) if i % 10 == 0)

    train_records = (n_files - n_val_files) * n_frames
    val_records = n_val_files * n_frames

    history = np.load(MODELS / f"{decoder}_BAT_decoder" / f"{decoder}_BAT_history.npz")

    best_epoch = int(np.argmin(history["val_loss"])) + 1

    reader = tf.train.load_checkpoint(checkpoint(decoder))

    iterations = int(reader.get_tensor("optimizer/_iterations/.ATTRIBUTES/VARIABLE_VALUE"))

    lr = float(reader.get_tensor("optimizer/_learning_rate/.ATTRIBUTES/VARIABLE_VALUE"))

    assert np.isclose(lr, learning_rate), (decoder, lr)

    # the checkpoint is saved at the best epoch
    steps, remainder = divmod(iterations, best_epoch)

    assert remainder == 0, (decoder, iterations, best_epoch)

    assert steps == train_records // BATCH_SIZE, (decoder, steps, train_records)

    return {
        "train_records": train_records,
        "val_records": val_records,
        "steps_per_epoch": steps,
        "best_epoch": best_epoch,
        "adam_iterations": iterations,
    }


# ---------------------------------------------------------------------------
# output
# ---------------------------------------------------------------------------

def row(name, values):
    return f"| {name} | " + " | ".join(
        f"{v:,}" if isinstance(v, int) else str(v) for v in values
    ) + " |"


def write_tables(s1, s2, shared):
    """Markdown versions of the two tables."""

    labels = [label for _, label, _ in DECODERS]

    head = ["| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]

    def per(key):
        return [s1[label][key] for label in labels]

    def target(kind):
        return [s1[label]["targets"][kind] or "–" for label in labels]

    t1 = head + [
        "| *Target coordinates* |" + " |" * len(labels),
        row("Root position (TN)", target("root position")),
        row("Root angles (vM)", target("root angles")),
        row("Root polar angle (K)", target("root polar angle")),
        row("Bond lengths (TN)", target("bond")),
        row("Bond angles (TN)", target("angle")),
        row("Torsions (vM)", target("torsion")),
        row("Total, D_k", per("target_dim")),
        row("Excluded H bonds", [len(s1[label]["excluded_XH_bonds"]) for label in labels]),
        "| *Network dimensions* |" + " |" * len(labels),
        row("Periodic coordinates, P_k", per("periodic_dofs")),
        row("MADE inputs, D_k + P_k", per("made_inputs")),
        row("Embedding, d_embed", per("d_embed")),
        row("Conditioning, d_embed + 9", per("conditioning")),
        row("Base-distribution outputs", per("base_outputs")),
        "| *Model parameters* |" + " |" * len(labels),
        row("Embedding network", per("params_embedding")),
        row("Base-distribution network", per("params_base")),
        row("Normalizing flow", per("params_flow")),
        row("Total parameters", per("params_total")),
        row("Free parameters", per("params_free")),
    ]

    t2 = ["| Parameter | Value |", "|---|---|"]
    t2 += [f"| {name} | {value} |" for name, value in shared]
    t2 += [""] + head + [
        row("Training records", [s2[label]["train_records"] for label in labels]),
        row("Validation records", [s2[label]["val_records"] for label in labels]),
        row("Steps per epoch", [s2[label]["steps_per_epoch"] for label in labels]),
        row("Best epoch", [s2[label]["best_epoch"] for label in labels]),
    ]

    (OUT / "table_s1.md").write_text("\n".join(t1) + "\n")
    (OUT / "table_s2.md").write_text("\n".join(t2) + "\n")

    print("Table S1\n" + "\n".join(t1) + "\n\nTable S2\n" + "\n".join(t2))


def compare_with_archive(s1, s2):
    """Compare every per-decoder value with the archived facts."""

    arch_file = ARCHIVE / "arch_facts.json"
    train_file = ARCHIVE / "train_facts.json"

    if not (arch_file.is_file() and train_file.is_file()):
        print(f"\n{ARCHIVE} not found: comparison skipped")
        return True

    arch = json.loads(arch_file.read_text())["per_decoder_table"]
    train = json.loads(train_file.read_text())

    records = next(f["value"] for f in train["facts"]
                   if str(f.get("statement", "")).startswith("Training / validation records"))

    pairs = {
        "target_dim": "target_dim", "periodic_dofs": "periodic_dofs",
        "made_inputs": "made_input_width", "d_embed": "d_embed",
        "conditioning": "h_k_width", "base_outputs": "base_params",
        "params_embedding": "params_embedding", "params_base": "params_base_mlp",
        "params_flow": "params_flow", "params_total": "params_stored",
        "params_free": "params_free",
    }

    kinds = {"root position": "root position", "root angles": "root orientation (periodic)",
             "root polar angle": "root polar angle", "bond": "bond", "angle": "angle",
             "torsion": "torsion"}

    failures, n = [], 0

    for _, label, _ in DECODERS:

        a, t = arch[label], train["per_decoder_table"][label]

        checks = [(k, s1[label][k], a[v]) for k, v in pairs.items()]
        checks += [(f"targets/{k}", s1[label]["targets"][k], a["dofs_by_kind"].get(v, 0))
                   for k, v in kinds.items()]
        checks += [("excluded_XH_bonds", sorted(s1[label]["excluded_XH_bonds"]),
                    sorted(a["excluded_XH_bonds"]))]
        checks += [("best_epoch", s2[label]["best_epoch"], t["best_epoch"]),
                   ("steps_per_epoch", s2[label]["steps_per_epoch"], t["steps_per_epoch"]),
                   ("adam_iterations", s2[label]["adam_iterations"],
                    t["adam_iterations_in_checkpoint"]),
                   ("train_records", s2[label]["train_records"], records[label][0])]

        if len(records[label]) > 1:
            checks.append(("val_records", s2[label]["val_records"], records[label][1]))

        for key, got, want in checks:
            n += 1
            if got != want:
                failures.append(f"{label} {key}: {got} (archived {want})")

    print(f"\nComparison with {ARCHIVE.relative_to(DATA.parent)}: "
          f"{n - len(failures)} of {n} values identical")

    for f in failures:
        print(f"  DIFFERS: {f}")

    print("  PASS" if not failures else "  FAIL")

    return not failures


def main():

    OUT.mkdir(parents=True, exist_ok=True)

    shared, learning_rate = shared_settings()

    n_molecules, n_frames = molecules_and_frames()

    print(f"Reference run: {n_molecules} molecules, {n_frames} frames\n")

    s1, s2 = {}, {}

    for decoder, label, bat_labels in DECODERS:
        s1[label] = decoder_facts(decoder, bat_labels)
        s2[label] = training_facts(decoder, len(bat_labels), n_molecules,
                                   n_frames, learning_rate)

    write_tables(s1, s2, shared)

    (OUT / "tables.json").write_text(json.dumps(
        {"table_s1": s1, "table_s2": s2, "shared_settings": dict(shared)}, indent=1
    ))

    ok = compare_with_archive(s1, s2)

    print(f"\nSaved {OUT / 'table_s1.md'}, {OUT / 'table_s2.md'} and {OUT / 'tables.json'}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
