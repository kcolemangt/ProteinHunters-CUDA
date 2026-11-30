"""Plot the published matched-seed CDR PercentX pilot, preserving seed variation.

uv run --no-project --with matplotlib python tools/render_cdr_percentx.py
"""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--report", type=Path, default=ROOT / "docs/cdr-percentx-20261129.json"
    )
    args = parser.parse_args(argv)
    report = json.loads(args.report.read_text())
    if not report["all_complete"]:
        raise ValueError("Plot only complete independent assessments")
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.4))
    fig.subplots_adjust(left=0.065, right=0.98, top=0.70, bottom=0.34, wspace=0.26)
    settings = sorted(report["conditions"]["percents"])
    colors = {"boltz2": "#2563eb", "esmfold2_fast": "#d97706"}
    labels = {
        "boltz2": "Designed with Boltz2",
        "esmfold2_fast": "Designed with ESMFold2-fast",
    }
    for model in sorted(colors):
        rows = [row for row in report["runs"] if row["model"] == model]
        series = []
        for seed in report["conditions"]["seeds"]:
            arm = {row["percent"]: row for row in rows if row["seed"] == seed}
            series.append(
                [
                    [
                        arm[p]["best_iptm"],
                        arm[p]["independent"]["iptm"],
                        arm[p]["best_cdr_mutations"],
                    ]
                    for p in settings
                ]
            )
        series = np.asarray(series, dtype=float)
        for col, ax in enumerate(axes):
            for values in series:
                ax.plot(
                    settings,
                    values[:, col],
                    "-o",
                    color=colors[model],
                    alpha=0.20,
                    lw=1,
                    ms=3,
                )
            ax.plot(
                settings,
                series[:, :, col].mean(axis=0),
                "-o",
                color=colors[model],
                lw=2.5,
                ms=6,
                label=labels[model],
            )
    parent = report["parent_control"]["iptm"]
    axes[1].axhline(
        parent,
        color="#6b7280",
        ls="--",
        lw=1.2,
        label=f"Unmodified parent ({parent:.2f})",
    )
    axes[2].plot(
        settings,
        [
            next(
                row["mutable_cdr_positions"]
                for row in report["aggregate"]
                if row["percent"] == p
            )
            for p in settings
        ],
        ":",
        color="#6b7280",
        label="Allowed mutable positions",
    )
    for ax, title in zip(
        axes,
        [
            "Design-model best ipTM",
            "Independent AF3 ipTM",
            "CDR substitutions in winner",
        ],
    ):
        ax.set_title(title, fontsize=12, weight="bold", pad=12)
        ax.set_xticks(settings, [str(p) + "%" for p in settings])
        ax.set_xlabel("CDR PercentX", labelpad=8)
        ax.grid(alpha=0.18)
        ax.spines[["top", "right"]].set_visible(False)
    for ax in axes[:2]:
        ax.set_ylim(0, 1)
    axes[2].set_ylim(0, 39)
    axes[2].set_yticks([0, 10, 20, 30, 37])
    axes[1].legend(loc="upper left", fontsize=7, frameon=False)
    axes[2].legend(loc="upper left", fontsize=7, frameon=False)
    fig.text(
        0.06, 0.94, "Antibody CDR PercentX", fontsize=22, weight="bold", color="#172033"
    )
    fig.text(
        0.06,
        0.88,
        "One VHH–PD-L1 pair · 5 matched seeds · 8 cycles · 2 ABMPNN samples per cycle",
        fontsize=11,
    )
    fig.text(
        0.06,
        0.825,
        "Faint lines: individual seeds. Thick lines: means. Compare percentages within each design model.",
        fontsize=10,
    )
    fig.text(
        0.06,
        0.22,
        "AF3 refolds the highest design-model-ipTM candidate from each run; it does not select candidates.\n"
        "37 CDR positions; actual mutable counts are 9 / 19 / 28 / 37. Framework and protected CDR identities verified.\n"
        "Lower PercentX preserves more original CDR residues throughout redesign. Mask selection uses fixed seed 111.\n\n"
        "Computational confidence, not affinity or experimental binding. One pair and mask selection cannot establish\n"
        "a universal best percentage. Full seed-level results, acceptance gates and limitations accompany the report.",
        fontsize=9,
        va="top",
        linespacing=1.45,
        color="#374151",
    )
    destination = ROOT / "docs/assets"
    destination.mkdir(exist_ok=True)
    for extension in ("png", "svg"):
        path = destination / ("cdr-percentx." + extension)
        fig.savefig(
            path,
            dpi=180,
            facecolor="white",
            metadata={"Creator": "ProteinHunters Universe"},
        )
        if extension == "svg":
            path.write_text(
                "\n".join(line.rstrip() for line in path.read_text().splitlines())
                + "\n"
            )
        print(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
