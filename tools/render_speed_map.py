"""Render the historical README speed map from docs/benchmarks.md tables.

Optional rendering dependency (not needed for GPU workflows):
    uv run --no-project --with matplotlib python tools/render_speed_map.py

The Markdown tables remain the measurement source. This does not run a benchmark
or reinterpret the archived measurements as results for the current revision.
"""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def table(text, heading):
    section = text.split("## " + heading + "\n", 1)[1].split("\n## ", 1)[0]
    rows = {}
    for line in section.splitlines():
        match = re.match(r"\| `([^`]+)` \|(.+)\|", line)
        if match:
            rows[match[1]] = [float(value.strip()) for value in match[2].split("|")]
    if not rows:
        raise ValueError("Missing benchmark table: " + heading)
    return rows


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import LogNorm

    text = (ROOT / "docs/benchmarks.md").read_text()
    prediction, search = table(text, "Prediction"), table(text, "Design search")
    if set(prediction) != set(search) or len(prediction) != 11:
        raise ValueError("The speed map requires all 11 models in both tables")
    models = list(prediction)
    values = np.array(
        [
            [prediction[model][1], prediction[model][2], search[model][0]]
            for model in models
        ]
    )
    relative = values / values.min(axis=0)
    plt.rcParams.update({"font.family": "DejaVu Sans", "svg.fonttype": "none"})
    fig, ax = plt.subplots(figsize=(10.6, 8.5))
    fig.subplots_adjust(left=0.23, right=0.87, top=0.81, bottom=0.22)
    image = ax.imshow(
        relative, cmap="Blues", norm=LogNorm(vmin=1, vmax=relative.max()), aspect="auto"
    )
    ax.set_yticks(range(len(models)), labels=models, fontsize=11)
    ax.set_xticks(
        range(3),
        labels=[
            "Warm prediction\n3 recycles · seconds",
            "Warm prediction\n10 recycles · seconds",
            "PD-L1 gradient search\nmilliseconds per step",
        ],
        fontsize=10,
    )
    ax.xaxis.tick_top()
    ax.tick_params(length=0, pad=9)
    for row in range(len(models)):
        for col in range(3):
            value = values[row, col]
            label = f"{value:.2f} s" if col < 2 else f"{value:.0f} ms"
            ax.text(
                col,
                row,
                label,
                ha="center",
                va="center",
                fontsize=11,
                color="white" if relative[row, col] > 2.3 else "#172033",
            )
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 3), minor=True)
    ax.set_yticks(np.arange(-0.5, len(models)), minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    bar = fig.colorbar(image, ax=ax, fraction=0.045, pad=0.04, ticks=[1, 2, 3, 4])
    bar.ax.set_yticklabels(["1×", "2×", "3×", "4×"])
    bar.set_label("Time / fastest in each column", fontsize=10)
    fig.text(
        0.06, 0.955, "Historical speed map", fontsize=23, weight="bold", color="#172033"
    )
    fig.text(
        0.06,
        0.917,
        "A100 80 GB PCIe · lower is faster · raw measured values in cells",
        fontsize=12,
    )
    fig.text(
        0.06,
        0.17,
        "Prediction: 94-residue binder + 117-residue target, bucket 256, 200 diffusion steps;\n"
        "three warm repeats. Search: PD-L1 114 aa + binder 120 aa, 1,024 MSA rows;\n"
        "median steps 1–124 of a 125-step search. Different workloads across columns.\n\n"
        "Development snapshots, not a fresh benchmark of the latest revision. Different models;\n"
        "no accuracy or binding comparison. Single-target resident-worker measurements;\n"
        "the new serial multi-target worker startup costs are not represented.",
        fontsize=9,
        linespacing=1.45,
        color="#374151",
        va="top",
    )
    destination = ROOT / "docs/assets"
    destination.mkdir(exist_ok=True)
    for extension in ("svg", "png"):
        path = destination / ("speed-map." + extension)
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
