"""Render the measured control confidence and per-domain framework accuracy."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument(
        "--output", type=Path, required=True, help="Output stem for PNG and SVG"
    )
    args = parser.parse_args()
    data = json.loads(args.report.read_text())["control_summary_seed111"]
    models = sorted({row["model"] for row in data})
    modes = ("single", "framework", "full")
    fig, axes = plt.subplots(1, 2, figsize=(11, 6.5), layout="constrained")
    specifications = [
        ("framework_ca_plddt_mean", "Framework Cα pLDDT", "YlGn", 100, ".1f"),
        (
            "max_domain_framework_rmsd_mean_angstrom",
            "Framework Cα RMSD (Å)",
            "YlOrRd",
            11,
            ".2f",
        ),
    ]
    for axis, (key, title, cmap, limit, digits) in zip(axes, specifications):
        matrix = np.array(
            [
                [
                    next(
                        row[key]
                        for row in data
                        if (row["model"], row["mode"]) == (model, mode)
                    )
                    for mode in modes
                ]
                for model in models
            ]
        )
        plot = axis.imshow(matrix, cmap=cmap, vmin=0, vmax=limit, aspect="auto")
        axis.set_xticks(range(3), ["No MSA", "Framework only", "CDRs retained"])
        axis.set_yticks(range(len(models)), models)
        axis.set_title(title, pad=14)
        for i, row in enumerate(matrix):
            for j, value in enumerate(row):
                axis.text(
                    j,
                    i,
                    format(value, digits),
                    ha="center",
                    va="center",
                    color="white" if value / limit > 0.65 else "black",
                    fontsize=10,
                )
        fig.colorbar(plot, ax=axis, shrink=0.85)
    fig.suptitle(
        "Ten experimental antibody constructs · eleven native predictors", fontsize=15
    )
    fig.supxlabel(
        "Matched seed 111; no templates. RMSD: mean of each construct’s worst independently aligned domain.\nFull ESMFold2: exact precision in all conditions; other models: default fast precision.",
        fontsize=9,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(args.output.with_suffix(".png"), dpi=200)
    svg = args.output.with_suffix(".svg")
    fig.savefig(svg)
    svg.write_text(
        "\n".join(line.rstrip() for line in svg.read_text().splitlines()) + "\n"
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
