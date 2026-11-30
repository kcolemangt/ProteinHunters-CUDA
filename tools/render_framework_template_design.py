"""Plot paired design-template effects under both common AF3 assessments."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text())
    if not report["execution_complete"]:
        parser.error("The complete comparison is required for publication")
    rows = sorted(report["summary"], key=lambda r: r["model"])
    fig, axes = plt.subplots(
        1, 2, figsize=(12, 7), sharey=True, sharex=True, layout="constrained"
    )
    endpoints = [0.0]
    for axis, condition, title in zip(
        axes,
        ("msa", "template"),
        (
            "Primary: framework MSA, no assessment template",
            "Secondary: antibody single sequence + framework template",
        ),
    ):
        for i, row in enumerate(rows):
            stats = row["assessments"][condition]["paired_iptm"]
            delta = stats["template_minus_single_mean"]
            low, high = stats["hierarchical_bootstrap_95_interval"]
            endpoints += [low, high]
            axis.errorbar(
                delta,
                i,
                xerr=[[max(0, delta - low)], [max(0, high - delta)]],
                fmt="o",
                capsize=3,
                color="#3565a0",
            )
        axis.axvline(0, ls="--", color="#777777", lw=1)
        axis.grid(axis="x", alpha=0.2)
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_title(title, fontsize=11)
        axis.set_xlabel("Paired AF3 ipTM change: design with − without template")
    axes[0].set_yticks(
        range(len(rows)),
        [r["model"] + (" *" if r["model"] == "alphafold3" else "") for r in rows],
    )
    axes[0].invert_yaxis()
    axes[0].set_xlim(min(endpoints) - 0.04, max(endpoints) + 0.04)
    fig.suptitle(
        "Does adding framework templates during CDR design improve the resulting sequences?",
        fontsize=14,
    )
    fig.supxlabel(
        "Nine compatible designers · three contexts × three paired seeds · eight cycles × two ABMPNN samples.\n"
        "Antibody MSA absent in both design arms; target MSAs fixed. Each assessor supplies the same evidence to both sets of winners.\n"
        "95% hierarchical bootstrap intervals resample contexts then seeds. Small computational panel, not affinity. * AF3: same-model reassessment.",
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
