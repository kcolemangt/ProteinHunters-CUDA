"""Plot common-AF3 validation scores and paired framework-MSA effects."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if not report["execution_complete"]:
        parser.error("Plot publication requires the complete designer comparison")
    rows = sorted(report["summary"], key=lambda row: row["model"])
    fig, axes = plt.subplots(1, 3, figsize=(15, 7), layout="constrained", sharey=True)
    colors = {"single": "#3565a0", "framework": "#d57b25"}
    labels = [
        row["model"] + (" *" if row["model"] == "alphafold3" else "") for row in rows
    ]
    for i, row in enumerate(rows):
        for axis, metric in zip(
            axes[:2], ("af3_iptm_mean", "af3_holo_binder_plddt_mean_0_100")
        ):
            a, b = [row["arms"][mode][metric] for mode in ("single", "framework")]
            axis.plot([a, b], [i, i], color="#aaaaaa", lw=2)
            for mode, value in (("single", a), ("framework", b)):
                axis.scatter(value, i, color=colors[mode], s=45, zorder=3)
        stats = row["paired_af3_iptm"]
        delta = stats["framework_minus_single_mean"]
        low, high = stats["hierarchical_bootstrap_95_interval"]
        color = "#2f7a57" if delta > 1e-6 else "#aa4545" if delta < -1e-6 else "#777777"
        axes[2].errorbar(
            delta,
            i,
            xerr=[[max(0, delta - low)], [max(0, high - delta)]],
            fmt="o",
            color=color,
            capsize=3,
        )
    axes[0].set_yticks(range(len(rows)), labels)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1)
    axes[1].set_xlim(0, 100)
    axes[0].set_title("AF3 ipTM · mean of nine winners")
    axes[1].set_title("AF3 binder pLDDT · bound, 0–100")
    axes[2].set_title("Paired AF3 ipTM change · 95% interval")
    axes[2].set_xlabel("Framework MSA minus no binder MSA")
    axes[2].axvline(0, color="#666666", ls="--", lw=1)
    for axis in axes:
        axis.grid(axis="x", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
    fig.suptitle("Eleven antibody designers, common AF3 validation", fontsize=16)
    axes[0].legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=colors[mode], label=label)
            for mode, label in (
                ("single", "Design without binder MSA"),
                ("framework", "Design with framework MSA"),
            )
        ],
        loc="lower right",
        fontsize=8,
    )
    fig.supxlabel(
        "Three contexts × three matched seeds; eight cycles × two ABMPNN samples. Same AF3 framework/target evidence; each query is its selected design.\nIntervals resample contexts then seed pairs; small-panel uncertainty, not affinity. * AF3 designer: same-model reassessment.",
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
