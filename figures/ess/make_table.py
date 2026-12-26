"""
Make Table 1: plain-Boltzmann effective sample size and energy of the
kept structures at successive selection stages, four runs each.

Reads outputs/ess/ess_runs.csv (written by compute_ess.py). Every cell
is the mean +/- SD (n - 1) of the four runs; the paper run is listed
first and marked with a dagger. The printed decimals are those of the
paper: raw ESS 2, Ionides ESS 1, P99.00 ESS 0, U - U_ref 2 (with sign).

If the archived values of the paper are present
(data/analysis/table1/four_run_values.json, from the data record),
every run value, mean and SD is compared with them, and so is every
printed cell.

Outputs: outputs/ess/table1.md and outputs/ess/table1_cells.csv.
"""

import csv
import json
import os
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]

DATA = Path(os.environ.get("BOLTZMAP_DATA", ROOT / "data"))

OUT = ROOT / "outputs" / "ess"

ARCHIVE = DATA / "analysis" / "table1" / "four_run_values.json"

ROWS = ["pure_flow", "bead_k1", "k16", "k64", "k256"]

RUNS = ["paper", "r1", "r2", "r3"]

# column key in ess_runs.csv, header, decimals, explicit sign,
# key in four_run_values.json
COLUMNS = [
    ("raw_ess", "Raw ESS", 2, False, "raw"),
    ("ionides_ess", "Ionides ESS", 1, False, "ionides"),
    ("p99_ess", "P99.00 ESS", 0, False, "pct"),
    ("u_minus_uref", "U − U_ref (kJ/mol)", 2, True, "u_ref"),
]

ARCHIVE_ROW = {
    "pure_flow": "pure_flow",
    "bead_k1": "bead_k1",
    "k16": "k16_corrected",
    "k64": "k64_corrected",
    "k256": "k256_corrected",
}


def number(x, decimals, sign):
    """Printed number, with a Unicode minus sign."""

    text = f"{x:+.{decimals}f}" if sign else f"{x:.{decimals}f}"

    return text.replace("-", "−")


def load_runs():
    """{row: {"stage": ..., run: {column: value}}} from ess_runs.csv."""

    runs = {}

    with open(OUT / "ess_runs.csv") as fh:
        for line in csv.DictReader(fh):
            row = runs.setdefault(line["row"], {"stage": line["stage"]})
            row[line["run"]] = {c[0]: float(line[c[0]]) for c in COLUMNS}

    return runs


def make_cells(runs):
    """Mean, SD and printed cell of every row and column."""

    cells = []

    for row in ROWS:
        for key, header, decimals, sign, _ in COLUMNS:

            values = [runs[row][run][key] for run in RUNS]

            mean = statistics.mean(values)
            sd = statistics.stdev(values)

            printed = [number(v, decimals, sign) for v in values]

            cells.append({
                "row": row,
                "stage": runs[row]["stage"],
                "column": key,
                "header": header,
                "values": values,
                "mean": mean,
                "sd": sd,
                "mean_sd": (
                    f"{number(mean, decimals, sign)} ± "
                    f"{number(sd, decimals, False)}"
                ),
                "printed_values": printed,
            })

    return cells


def write_table(cells):
    """Markdown table: mean ± SD, then the four runs (paper run first)."""

    lines = [
        "| Stage | " + " | ".join(c[1] for c in COLUMNS) + " |",
        "|---|" + "---|" * len(COLUMNS),
    ]

    for row in ROWS:

        row_cells = [c for c in cells if c["row"] == row]

        entries = []

        for c in row_cells:
            first, *rest = c["printed_values"]
            runs = ", ".join([first + "†"] + rest)
            entries.append(f"{c['mean_sd']} ({runs})")

        lines.append(
            f"| {row_cells[0]['stage']} | " + " | ".join(entries) + " |"
        )

    lines += [
        "",
        "Mean ± SD (n − 1) over four runs: the paper run (†) and three "
        "replicate decodes r1–r3 of the same 10,000 CG frames.",
    ]

    (OUT / "table1.md").write_text("\n".join(lines) + "\n")

    with open(OUT / "table1_cells.csv", "w", newline="") as fh:

        writer = csv.writer(fh)

        writer.writerow(
            ["row", "column", "mean", "sd", "mean_sd"]
            + [f"{run}_value" for run in RUNS]
        )

        for c in cells:
            writer.writerow(
                [c["row"], c["column"], repr(c["mean"]), repr(c["sd"]),
                 c["mean_sd"]]
                + [repr(v) for v in c["values"]]
            )

    print("\n".join(lines))


def relative(a, b):
    """Relative difference of two numbers."""

    if a == b:
        return 0.0

    return abs(a - b) / max(abs(a), abs(b))


def compare_with_archive(cells):
    """Compare every value and printed cell with four_run_values.json."""

    if not ARCHIVE.is_file():
        print(f"\n{ARCHIVE} not found: comparison skipped")
        return True

    archive = {r["key"]: r for r in json.loads(ARCHIVE.read_text())["rows"]}

    worst = 0.0
    n_values = 0
    printed_ok = 0
    failures = []

    for c in cells:

        col = next(x[4] for x in COLUMNS if x[0] == c["column"])

        ref = archive[ARCHIVE_ROW[c["row"]]]["cells"][col]

        for got, want in zip(
            c["values"] + [c["mean"], c["sd"]],
            ref["values"] + [ref["mean"], ref["sd"]],
        ):
            worst = max(worst, relative(got, want))
            n_values += 1

        if (c["mean_sd"] == ref["printed"]["mean_sd"]
                and c["printed_values"] == ref["printed"]["values"]):
            printed_ok += 1
        else:
            failures.append(
                f"{c['stage']}, {c['header']}: {c['mean_sd']} "
                f"(paper {ref['printed']['mean_sd']})"
            )

    ok = worst <= 1e-9 and not failures

    print(f"\nComparison with {ARCHIVE.relative_to(DATA.parent)}:")
    print(f"  {n_values} values (runs, means, SDs): "
          f"largest relative difference {worst:.1e}")
    print(f"  {printed_ok} of {len(cells)} printed cells identical")

    for f in failures:
        print(f"  DIFFERS: {f}")

    print("  PASS" if ok else "  FAIL")

    return ok


def main():

    cells = make_cells(load_runs())

    write_table(cells)

    ok = compare_with_archive(cells)

    print(f"\nSaved {OUT / 'table1.md'} and {OUT / 'table1_cells.csv'}")

    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
