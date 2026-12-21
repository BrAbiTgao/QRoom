"""Visualize trade-offs across call cohorts without pooling closed loops."""

import argparse
import csv
from pathlib import Path

import matplotlib.pyplot as plt


def plot(folder, out):
    with (folder / "p14-complete.csv").open() as f:
        rows = {
            (r["case"], r["arm"], r["group"]): float(r["mean_ms"]) / 1000
            for r in csv.DictReader(f)
        }
    colors = ["#29446a", "#00846b", "#c7522e"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.14, top=0.72, wspace=0.12)
    fig.text(
        0.04,
        0.913,
        "Which calls benefit from earlier admission?",
        size=17,
        weight="bold",
    )
    fig.text(
        0.04,
        0.843,
        "Mean client TTFT (seconds)    /    Same queue-aware KV eviction in all three policies",
        size=11,
    )
    top = max(
        rows[c, a, g]
        for c in ("pace", "reverse", "pressure")
        for a in ("q-lru", "q-pace", "q-depth")
        for g in ("first", "second", "later")
        if (c, a, g) in rows
    )
    for ax, case, label in zip(
        axes,
        ("pace", "reverse", "pressure"),
        ("16 agents  /  517", "16 agents  /  631", "20 agents  /  863"),
        strict=True,
    ):
        ax.set_title(label, loc="left", weight="bold", size=11)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        ax.set_ylim(0, 1.12 * top)
        ax.grid(axis="y", color="#dfe4ea")
        ax.set_xticks([0, 1, 2], ["First", "Second", "Later"])
        arms = [("q-lru", "FCFS"), ("q-pace", "Paced")]
        if case != "pace":
            arms.append(("q-depth", "Longest hit"))
        for j, (arm, name) in enumerate(arms):
            v = [rows[case, arm, g] for g in ("first", "second", "later")]
            bars = ax.bar(
                [i + (j - (len(arms) - 1) / 2) * 0.27 for i in range(3)],
                v,
                width=0.25,
                color=colors[j],
                label=name,
            )
            ax.bar_label(bars, fmt="%.1f", padding=2, fontsize=8)
    fig.legend(
        *axes[1].get_legend_handles_labels(),
        loc="upper right",
        bbox_to_anchor=(0.99, 0.985),
        ncol=3,
        frameon=False,
        fontsize=10,
    )
    with out.open("xb") as f:
        fig.savefig(f, format="png", dpi=144)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    plot(a.folder, a.output)
